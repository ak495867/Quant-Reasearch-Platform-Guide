# Build a Quant Research Platform

> *"A strategy is an idea. A research platform is the machine that prevents the idea from quietly cheating."*

## The Concept

A quant research platform is not merely a notebook with a moving average and a suspiciously beautiful equity curve. It is a system for collecting market data, defining features, generating signals, constructing portfolios, simulating execution, measuring risk, recording experiments, and making every result reproducible.

This guide builds a compact research platform in Python. The platform is intentionally small enough to understand in a notebook, but it is organized around production-minded boundaries:

| Platform layer | Responsibility |
|----------------|----------------|
| Data layer | Download, validate, align, and cache market data |
| Feature layer | Convert raw observations into timestamped research variables |
| Strategy layer | Turn feature history into signals or desired positions |
| Portfolio layer | Apply exposure, leverage, concentration, and turnover rules |
| Execution layer | Apply prices, delays, transaction costs, and slippage assumptions |
| Evaluation layer | Compute returns, risk, drawdowns, turnover, and benchmark comparisons |
| Experiment layer | Store configuration, metrics, artifacts, and provenance |

The platform uses public historical data from `yfinance` for a small educational universe. That source is convenient for learning, but serious research should reconcile data against a source with known licensing, corporate-action, timestamp, and survivorship properties.

---

## Core Philosophy

| Principle | What it means |
|-----------|---------------|
| **Data before signals** | Validate the data contract before trusting any feature |
| **Point-in-time logic** | A strategy can only use information available at the decision timestamp |
| **Pure transformations** | Feature functions should be deterministic and easy to test |
| **Strategy/execution separation** | A signal is not a fill, and a desired position is not a completed trade |
| **Benchmark everything** | Compare with buy-and-hold, equal-weight, and simple rules |
| **Costs are first-class** | Charge turnover costs and document slippage assumptions |
| **Artifacts are evidence** | Save configs, raw data metadata, equity curves, and trade logs |
| **Failures are results** | A model that fails cleanly teaches more than a model that wins mysteriously |
| **No live deployment by accident** | Research code should not be connected to real orders without explicit controls |

---

## The Platform Contract

The platform uses a daily bar-based event loop. At each decision date `t`, the strategy sees features computed from data at or before `t`, produces desired weights, and applies them to returns from `t+1` onward. The one-period delay is deliberate.

Let \(x_t\) be the feature matrix, \(s_t\) the signal, \(w_t\) the target portfolio weight, and \(r_{t+1}\) the next-period asset return. The simulation is:

\[
w_t = g(s_t, \text{risk limits}, \text{portfolio state}),
\]

\[
r^p_{t+1} = w_t^\top r_{t+1} - c \cdot \|w_t - w_{t-1}\|_1,
\]

where `c` is a cost rate per unit turnover. The platform records both gross and net returns so the cost impact is visible rather than buried under a rug labeled “implementation details.”

The architecture is deliberately modular. You should be able to replace the strategy without rewriting the data validator, replace the execution model without rewriting the feature pipeline, and replace the benchmark without rewriting the entire notebook.

---

## What You Will Build

| Component | Notebook implementation |
|-----------|-------------------------|
| Data universe | `SPY`, `QQQ`, `TLT`, `GLD` adjusted prices |
| Data validation | Missing-value, duplicate-index, monotonic-date, and return checks |
| Feature pipeline | Lagged momentum, moving-average gap, volatility, and cross-asset breadth |
| Strategy | Cross-sectional momentum signal |
| Portfolio rules | Dollar-neutral-ish normalized weights with gross-exposure cap |
| Execution | Next-period return application with turnover cost |
| Benchmarks | Equal-weight and buy-and-hold comparators |
| Metrics | CAGR-like annualized return, volatility, Sharpe, max drawdown, turnover |
| Experiment tracking | JSON manifest, CSV metrics, and saved equity curve |
| Safety boundary | No broker connection and no live order submission |

The sample strategy is not presented as an investment recommendation. It is a platform test fixture: simple enough to audit, complex enough to exercise every layer.

---

## Notebook Runbook

Open a notebook in [Google Colab](https://colab.research.google.com/) or [Kaggle Notebooks](https://www.kaggle.com/code), enable a GPU only if later strategy models need one, and run the cells from top to bottom. The core platform is CPU-friendly.

Run the complete notebook before modifying individual components. Then change one layer at a time. If the output changes after a feature edit, you should be able to identify whether the change came from data alignment, signal construction, portfolio mapping, execution, or evaluation.

---

## Cell 1 — Install and import dependencies

```python
# The platform begins with boring plumbing. Boring plumbing is good plumbing.
!pip -q install -U yfinance pandas numpy matplotlib seaborn scikit-learn
```

```python
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

SEED = 1337
random.seed(SEED)
np.random.seed(SEED)

print("numpy:", np.__version__)
print("pandas:", pd.__version__)
```

## Cell 2 — Define the platform configuration

```python
@dataclass
class PlatformConfig:
    assets: tuple = ("SPY", "QQQ", "TLT", "GLD")
    start: str = "2012-01-01"
    end: str | None = None
    test_start: str = "2019-01-01"
    rebalance_every: int = 5
    lookback_days: int = 60
    volatility_window: int = 20
    gross_exposure: float = 1.0
    max_weight: float = 0.60
    transaction_cost_bps: float = 10.0
    annualization: int = 252
    output_dir: str = "quant_platform_outputs"

cfg = PlatformConfig()
Path(cfg.output_dir).mkdir(exist_ok=True)
print(asdict(cfg))
```

## Cell 3 — Build the data layer

```python
def download_prices(cfg):
    """Download adjusted daily close data and normalize its column layout."""
    raw = yf.download(
        list(cfg.assets),
        start=cfg.start,
        end=cfg.end,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )

    if raw.empty:
        raise RuntimeError("No market data returned.")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            prices = raw["Close"].copy()
        elif "Close" in raw.columns.get_level_values(1):
            prices = raw.xs("Close", level=1, axis=1).copy()
        else:
            raise RuntimeError(f"Cannot locate Close columns: {raw.columns}")
    else:
        prices = raw[["Close"]].copy()
        prices.columns = list(cfg.assets)

    prices = prices.reindex(columns=list(cfg.assets))
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices.sort_index().dropna(how="all").ffill()
    return prices


prices = download_prices(cfg)
print(prices.head())
print(prices.tail())
```

## Cell 4 — Validate the data contract

```python
def validate_prices(prices, assets):
    """Fail loudly when the data violates assumptions required by the backtest."""
    checks = {}
    checks["columns_match"] = list(prices.columns) == list(assets)
    checks["index_is_datetime"] = isinstance(prices.index, pd.DatetimeIndex)
    checks["index_is_unique"] = prices.index.is_unique
    checks["index_is_sorted"] = prices.index.is_monotonic_increasing
    checks["no_missing_prices"] = not prices.isna().any().any()
    checks["all_prices_positive"] = bool((prices > 0).all().all())

    for name, passed in checks.items():
        print(f"{name:>24s}: {'PASS' if passed else 'FAIL'}")

    if not all(checks.values()):
        raise ValueError("Price data failed validation.")

    # A checksum provides a lightweight record of which table was used.
    checksum = hashlib.sha256(
        pd.util.hash_pandas_object(prices, index=True).values.tobytes()
    ).hexdigest()
    return checks, checksum


validation_checks, data_checksum = validate_prices(prices, cfg.assets)
returns = prices.pct_change().dropna()
print("data checksum:", data_checksum)
```

## Cell 5 — Create the feature layer

```python
def build_features(prices, cfg):
    """Create lagged features; the shift keeps the next return out of the inputs."""
    returns = prices.pct_change()
    feature_frames = []

    for asset in cfg.assets:
        asset_returns = returns[asset]
        asset_prices = prices[asset]
        frame = pd.DataFrame(index=prices.index)
        frame[f"{asset}_mom_20"] = asset_returns.rolling(20).sum().shift(1)
        frame[f"{asset}_mom_60"] = asset_returns.rolling(60).sum().shift(1)
        frame[f"{asset}_vol_20"] = asset_returns.rolling(cfg.volatility_window).std().shift(1)
        frame[f"{asset}_ma_gap"] = (
            asset_prices / asset_prices.rolling(cfg.lookback_days).mean() - 1
        ).shift(1)
        feature_frames.append(frame)

    market_return = returns.mean(axis=1)
    market_features = pd.DataFrame(index=prices.index)
    market_features["breadth"] = (returns > 0).mean(axis=1).shift(1)
    market_features["market_vol"] = market_return.rolling(20).std().shift(1)
    feature_frames.append(market_features)

    features = pd.concat(feature_frames, axis=1)
    return features.replace([np.inf, -np.inf], np.nan).dropna()


features = build_features(prices, cfg)
print("feature matrix shape:", features.shape)
print(features.head())
```

## Cell 6 — Define the strategy interface

```python
class Strategy:
    """Small interface: features in, desired weights out."""

    name = "base_strategy"

    def weights(self, feature_row, prices_row, state):
        raise NotImplementedError


class CrossSectionalMomentumStrategy(Strategy):
    name = "cross_sectional_momentum"

    def __init__(self, assets, max_weight, gross_exposure):
        self.assets = list(assets)
        self.max_weight = max_weight
        self.gross_exposure = gross_exposure

    def weights(self, feature_row, prices_row, state):
        scores = pd.Series(
            {
                asset: feature_row[f"{asset}_mom_60"]
                for asset in self.assets
            },
            dtype=float,
        )
        scores = scores.replace([np.inf, -np.inf], 0.0).fillna(0.0)

        # Cross-sectional centering creates relative rather than purely absolute
        # signals. We are comparing the assets in the universe to one another.
        scores = scores - scores.mean()
        if scores.abs().sum() == 0:
            return pd.Series(0.0, index=self.assets)

        weights = self.gross_exposure * scores / scores.abs().sum()
        weights = weights.clip(-self.max_weight, self.max_weight)

        if weights.abs().sum() > 0:
            weights = self.gross_exposure * weights / weights.abs().sum()
        return weights


strategy = CrossSectionalMomentumStrategy(
    assets=cfg.assets,
    max_weight=cfg.max_weight,
    gross_exposure=cfg.gross_exposure,
)
print("strategy:", strategy.name)
```

## Cell 7 — Build the execution and portfolio layer

```python
def apply_execution(target_weights, previous_weights, next_returns, cost_bps):
    """Apply next-period returns and charge costs on traded notional."""
    target_weights = target_weights.reindex(previous_weights.index).fillna(0.0)
    next_returns = next_returns.reindex(previous_weights.index)

    turnover = float((target_weights - previous_weights).abs().sum())
    cost = turnover * cost_bps / 10_000.0
    gross_return = float((target_weights * next_returns).sum())
    net_return = gross_return - cost

    return {
        "gross_return": gross_return,
        "net_return": net_return,
        "turnover": turnover,
        "cost": cost,
        "weights": target_weights,
    }
```

## Cell 8 — Run the event-driven backtest

```python
def run_backtest(prices, features, strategy, cfg):
    """Chronological research loop with a one-period execution delay."""
    returns = prices.pct_change()
    available_dates = features.index.intersection(returns.index)
    decision_dates = available_dates[available_dates >= pd.Timestamp(cfg.test_start)]

    previous_weights = pd.Series(0.0, index=list(cfg.assets))
    records = []
    last_weights = previous_weights.copy()

    for step, decision_date in enumerate(decision_dates):
        if step % cfg.rebalance_every != 0:
            # Hold previous target between rebalance dates.
            target_weights = last_weights.copy()
        else:
            feature_row = features.loc[decision_date]
            price_row = prices.loc[decision_date]
            target_weights = strategy.weights(feature_row, price_row, {})
            last_weights = target_weights.copy()

        # Shift to the next available observation before applying returns.
        next_positions = returns.index.searchsorted(decision_date, side="right")
        if next_positions >= len(returns.index):
            break
        next_date = returns.index[next_positions]
        next_returns = returns.loc[next_date]

        execution = apply_execution(
            target_weights,
            previous_weights,
            next_returns,
            cfg.transaction_cost_bps,
        )
        records.append(
            {
                "decision_date": decision_date,
                "execution_date": next_date,
                "gross_return": execution["gross_return"],
                "net_return": execution["net_return"],
                "turnover": execution["turnover"],
                "cost": execution["cost"],
                **{
                    f"weight_{asset}": execution["weights"][asset]
                    for asset in cfg.assets
                },
            }
        )
        previous_weights = target_weights

    result = pd.DataFrame(records).set_index("execution_date").sort_index()
    result["gross_equity"] = (1.0 + result["gross_return"]).cumprod()
    result["net_equity"] = (1.0 + result["net_return"]).cumprod()
    return result


backtest = run_backtest(prices, features, strategy, cfg)
print(backtest.head())
print("backtest rows:", len(backtest))
```

## Cell 9 — Add benchmark strategies

```python
def equal_weight_benchmark(returns, assets, cost_bps):
    weights = pd.Series(1.0 / len(assets), index=list(assets))
    gross = returns[list(assets)].dot(weights)
    turnover = pd.Series(0.0, index=returns.index)
    turnover.iloc[0] = weights.abs().sum()
    net = gross - turnover * cost_bps / 10_000.0
    return pd.DataFrame({"gross_return": gross, "net_return": net})


benchmark = equal_weight_benchmark(
    returns.loc[backtest.index],
    cfg.assets,
    cfg.transaction_cost_bps,
)
benchmark["net_equity"] = (1.0 + benchmark["net_return"]).cumprod()
print(benchmark.head())
```

## Cell 10 — Compute risk and performance metrics

```python
def summarize_returns(return_series, annualization=252):
    returns = pd.Series(return_series).dropna()
    equity = (1.0 + returns).cumprod()
    years = len(returns) / annualization
    annualized_return = equity.iloc[-1] ** (1.0 / max(years, 1e-12)) - 1.0
    annualized_volatility = returns.std(ddof=1) * np.sqrt(annualization)
    sharpe = (
        returns.mean() / returns.std(ddof=1) * np.sqrt(annualization)
        if returns.std(ddof=1) > 0
        else np.nan
    )
    drawdown = equity / equity.cummax() - 1.0

    return {
        "observations": int(len(returns)),
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe,
        "max_drawdown": drawdown.min(),
        "win_rate": (returns > 0).mean(),
        "ending_equity": equity.iloc[-1],
        "average_turnover": backtest["turnover"].mean(),
    }


metrics = pd.DataFrame(
    {
        "strategy": summarize_returns(backtest["net_return"], cfg.annualization),
        "equal_weight": summarize_returns(benchmark["net_return"], cfg.annualization),
    }
).T
print(metrics.round(4))
```

## Cell 11 — Plot equity, drawdown, weights, and turnover

```python
strategy_drawdown = backtest["net_equity"] / backtest["net_equity"].cummax() - 1.0
benchmark_drawdown = benchmark["net_equity"] / benchmark["net_equity"].cummax() - 1.0

fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
axes[0].plot(backtest["net_equity"], label="strategy")
axes[0].plot(benchmark["net_equity"], label="equal-weight benchmark")
axes[0].set_title("Net equity curves")
axes[0].legend()
axes[0].grid(alpha=0.25)

axes[1].plot(strategy_drawdown, label="strategy drawdown")
axes[1].plot(benchmark_drawdown, label="benchmark drawdown")
axes[1].set_title("Drawdowns")
axes[1].legend()
axes[1].grid(alpha=0.25)

weight_columns = [f"weight_{asset}" for asset in cfg.assets]
backtest[weight_columns].plot(ax=axes[2], title="Target weights")
axes[2].grid(alpha=0.25)

plt.tight_layout()
plt.show()

backtest["turnover"].plot(figsize=(14, 3), title="Turnover per execution date")
plt.grid(alpha=0.25)
plt.show()
```

## Cell 12 — Save the research artifacts

```python
manifest = {
    "config": asdict(cfg),
    "strategy": strategy.name,
    "data_checksum": data_checksum,
    "data_start": str(prices.index.min().date()),
    "data_end": str(prices.index.max().date()),
    "backtest_start": str(backtest.index.min().date()),
    "backtest_end": str(backtest.index.max().date()),
    "metrics": metrics.to_dict(orient="index"),
    "source_note": "Adjusted historical prices downloaded with yfinance for educational research.",
}

output_dir = Path(cfg.output_dir)
pd.DataFrame(metrics).to_csv(output_dir / "metrics.csv")
prices.to_csv(output_dir / "prices.csv")
features.to_csv(output_dir / "features.csv")
backtest.to_csv(output_dir / "backtest.csv")
(output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
print("saved artifacts to", output_dir.resolve())
```

---

## How the Layers Fit Together

The platform is designed so each layer can be tested in isolation. The data layer answers whether the price table is valid. The feature layer answers whether signals use the correct historical information. The strategy layer answers what positions the model wants. The execution layer answers what happened after costs and timing assumptions. The evaluation layer answers whether the result was worthwhile under the chosen definitions.

If those concerns are mixed in one function, debugging becomes a séance. If they are separate, you can test each one with small deterministic examples and replace components without rewriting the world.

---

## Research Standards

### Point-in-time data

Historical financial data can contain revisions, corporate actions, symbol changes, and survivorship problems. A serious platform should preserve the observation timestamp, publication timestamp when relevant, source, adjustment basis, and revision history. The example uses adjusted market prices and is therefore a teaching platform, not a full point-in-time institutional data system.

### Walk-forward validation

Time should flow in one direction. Fit on earlier observations, generate signals for later observations, and keep a final untouched period for model selection. Randomly shuffling time-series rows can contaminate validation with future regimes.

### Realistic execution

The current execution model charges a simple turnover cost. Extensions should add bid-ask spread, slippage, participation limits, market impact, delayed fills, overnight gaps, borrow fees, financing, and trading calendars. A signal that only survives zero-cost fills is a hypothesis, not a strategy.

### Risk and governance

Add exposure limits, leverage caps, concentration limits, sector or asset-class constraints, drawdown controls, kill switches, and a paper-trading monitor before connecting to any execution venue. Research code and live-order code should have different permissions and different failure containment.

---

## Upgrade Program

| Upgrade | Why it matters |
|---------|----------------|
| **Point-in-time fundamentals** | Prevents revised financial information from appearing before it was published |
| **Survivorship-free security master** | Preserves historical constituents and delisted instruments |
| **Feature store** | Reuses versioned features without silently changing definitions |
| **Event-driven execution simulator** | Models order timing, fills, and market microstructure more realistically |
| **Portfolio constraints** | Controls leverage, concentration, turnover, and liquidity |
| **Factor attribution** | Explains where portfolio returns and risks come from |
| **Experiment database** | Makes runs searchable instead of trapped in notebook scrollback |
| **Parameter sweeps with holdouts** | Tests sensitivity without spending the test set repeatedly |
| **Monitoring dashboard** | Compares expected versus realized signals, returns, costs, and exposures |
| **Paper-trading mode** | Tests operational behavior without sending live orders |
| **Model governance** | Adds versioning, approvals, audit logs, limits, rollback, and incident review |

---

## Common Failure Modes

### The data changes between runs

Providers revise histories, corporate actions, metadata, and coverage. Save the raw download or a checksum, record the date, and pin the transformation code. A result without a data snapshot is difficult to reproduce.

### The backtest is too good

Inspect feature shifts, execution timing, benchmark alignment, transaction costs, and missing data handling. Smooth returns are often a debugging request wearing a tuxedo.

### Strategy logic is tangled with execution logic

Split signal generation from order simulation. A strategy should produce desired positions. The execution model should decide what gets filled and at what cost.

### The platform becomes a monolith

Keep modules small: data, features, strategies, portfolios, execution, metrics, and artifacts. A 2,000-line notebook cell is not a platform. It is an archaeological site.

---

## What This Is and What It Is Not

### This Is

This is a compact research-platform blueprint with real historical data ingestion, validation, feature generation, strategy interfaces, portfolio mapping, execution costs, benchmarks, risk metrics, plots, and experiment artifacts.

### This Is Not

This is not a live trading system, broker integration, investment recommendation, or guarantee of future performance. It does not include institutional point-in-time fundamentals, a complete market simulator, exchange-specific order handling, or production-grade model governance.

> **The honest headline:** a research platform earns trust by making bad assumptions difficult to hide.

---

## References

[1]: https://github.com/ranaroussi/yfinance "yfinance source and documentation"

[2]: https://pandas.pydata.org/docs/ "pandas documentation"

[3]: https://scikit-learn.org/stable/ "scikit-learn documentation"

[4]: http://web.stanford.edu/~wfsharpe/art/sr/sr.htm "William F. Sharpe, The Sharpe Ratio"

[5]: https://portfoliooptimizationbook.com/book/8.2-seven-sins.html "The Seven Sins of Quantitative Investing"

---

**Project status:** Notebook-ready educational guide  
**Recommended workflow:** Validate the data layer, run the backtest, inspect execution assumptions, save artifacts, and only then extend the platform.

**Compliance note:** This guide is for research and analysis only, not personalized financial advice.
