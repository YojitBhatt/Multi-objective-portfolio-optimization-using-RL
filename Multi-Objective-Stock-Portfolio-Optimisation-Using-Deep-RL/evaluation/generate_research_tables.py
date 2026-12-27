"""Runs all 5 strategies on the shared out-of-sample window and generates tables & plots."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtesting.engine import BacktestEngine
from environment.portfolio_env import PortfolioEnv
from evaluation.metrics import compute_metrics
from models.agent import PPOAgent

CLEAN_DATA_PATH = Path("data/processed/clean_prices.csv")
REGIMES_PATH = Path("data/features/market_regimes.csv")
RESULTS_DIR = Path("data/research_results")
TEST_START_DATE = "2024-01-02"


def run_ppo_backtest(
    agent: PPOAgent,
    test_prices: pd.DataFrame,
    test_regimes: pd.DataFrame | None,
    include_regime: bool,
    engine: BacktestEngine,
):
    """Run deterministic PPO rollout using BacktestEngine for exact parity."""
    returns_mat = test_prices.pct_change().fillna(0.0).to_numpy(dtype=float)
    vol_mat = (
        test_prices.pct_change()
        .fillna(0.0)
        .rolling(window=20, min_periods=1)
        .std()
        .fillna(0.0)
        * np.sqrt(252.0)
    ).to_numpy(dtype=float)

    def weight_fn(t: int, cw: np.ndarray) -> np.ndarray:
        r_t = returns_mat[t]
        sigma_t = vol_mat[t]
        parts = [r_t, sigma_t]
        if include_regime:
            z = np.zeros(3, dtype=float)
            date = test_prices.index[t]
            if test_regimes is not None and date in test_regimes.index:
                rid = int(test_regimes.loc[date, "regime_id"])
                if rid in (0, 1, 2):
                    z[rid] = 1.0
            parts.append(z)
        parts.append(cw)
        parts.append(np.array([1.0 if t == 0 else 0.0], dtype=float))
        obs = np.concatenate(parts).astype(np.float32)
        return agent.predict_weights(obs)

    return engine.run_strategy_weights(test_prices, weight_fn)


def generate_all(
    clean_path: Path = CLEAN_DATA_PATH,
    regimes_path: Path = REGIMES_PATH,
    results_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    prices = pd.read_csv(clean_path, index_col=0, parse_dates=True)
    regimes = pd.read_csv(regimes_path, index_col=0, parse_dates=True)

    test_start_idx = int(prices.index.searchsorted(pd.Timestamp(TEST_START_DATE)))
    test_prices = prices.iloc[test_start_idx:]
    test_regimes = regimes.loc[test_prices.index]

    engine = BacktestEngine(initial_capital=1_000_000.0, transaction_cost_rate=0.0010)

    strategies = {
        "Equal Weight": engine.run_equal_weight(test_prices),
        "Buy & Hold": engine.run_buy_and_hold(test_prices),
        "Markowitz MVO": engine.run_markowitz(prices, test_start_idx=test_start_idx),
    }

    no_regime_path = Path("models/ppo_portfolio_no_regime.zip")
    regime_path = Path("models/ppo_portfolio.zip")
    if no_regime_path.exists():
        strategies["PPO (No Regime)"] = run_ppo_backtest(
            PPOAgent(no_regime_path), test_prices, None, False, engine
        )
    if regime_path.exists():
        strategies["Regime-Aware PPO"] = run_ppo_backtest(
            PPOAgent(regime_path), test_prices, test_regimes, True, engine
        )

    rows = []
    for name, res in strategies.items():
        m = compute_metrics(res.portfolio_values, res.turnovers, res.costs)
        m["Strategy"] = name
        rows.append(m)

    summary_df = pd.DataFrame(rows).set_index("Strategy")
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(results_dir / "experiment_results.csv")
    cols = ["Strategy"] + list(summary_df.columns)
    md_lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for strat, row in summary_df.iterrows():
        vals = [str(strat)] + [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.values]
        md_lines.append("| " + " | ".join(vals) + " |")
    (results_dir / "experiment_results_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Plot cumulative returns
    plt.figure(figsize=(10, 5))
    for name, res in strategies.items():
        plt.plot(res.portfolio_values.index, res.portfolio_values.values, label=name)
    plt.title("Out-of-Sample Portfolio Growth (INR)")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value (INR)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "cumulative_returns.png", dpi=150)
    plt.close()

    # Plot drawdowns
    plt.figure(figsize=(10, 4))
    for name, res in strategies.items():
        vals = res.portfolio_values
        dd = (vals / vals.cummax() - 1.0) * 100.0
        plt.plot(dd.index, dd.values, label=name)
    plt.title("Out-of-Sample Drawdown Comparison (%)")
    plt.xlabel("Date")
    plt.ylabel("Drawdown (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "drawdowns.png", dpi=150)
    plt.close()

    return summary_df


if __name__ == "__main__":
    print(generate_all())
