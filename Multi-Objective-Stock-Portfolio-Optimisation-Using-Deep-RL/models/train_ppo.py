"""Chronological split and PPO training script (regime-aware and no-regime ablation)."""

from pathlib import Path
import pandas as pd
import torch
from stable_baselines3 import PPO

from environment.portfolio_env import PortfolioEnv

CLEAN_DATA_PATH = Path("data/processed/clean_prices.csv")
REGIMES_PATH = Path("data/features/market_regimes.csv")
TRAIN_END_DATE = "2022-12-31"


def train_ppo_models(
    clean_path: Path = CLEAN_DATA_PATH,
    regimes_path: Path = REGIMES_PATH,
    total_timesteps: int = 30_000,
    seed: int = 42,
) -> None:
    """Train both Regime-Aware PPO and No-Regime PPO on the chronological train split."""
    prices = pd.read_csv(clean_path, index_col=0, parse_dates=True)
    regimes = pd.read_csv(regimes_path, index_col=0, parse_dates=True)

    train_prices = prices.loc[:TRAIN_END_DATE]
    train_regimes = regimes.loc[:TRAIN_END_DATE]

    configs = [
        ("models/ppo_portfolio", True),
        ("models/ppo_portfolio_no_regime", False),
    ]

    for save_dir, include_regime in configs:
        env = PortfolioEnv(
            prices=train_prices,
            regimes=train_regimes if include_regime else None,
            include_regime=include_regime,
        )
        model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=3e-4,
            n_steps=256,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            policy_kwargs={"net_arch": [64, 64], "activation_fn": torch.nn.Tanh},
            seed=seed,
            device="cpu",
            verbose=0,
        )
        model.learn(total_timesteps=total_timesteps)
        out_path = Path(save_dir)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(out_path))
        print(f"Saved model to {out_path}.zip")


if __name__ == "__main__":
    train_ppo_models()
