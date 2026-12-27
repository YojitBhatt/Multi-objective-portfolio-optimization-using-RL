"""FastAPI service orchestrating data, PPO inference, risk constraints, and virtual trading."""

from pathlib import Path
from typing import Any, Dict, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pandas as pd

from backend.schemas import PortfolioGenerateRequest, PortfolioGenerateResponse
from backtesting.simulator_bridge import VirtualTradingBridge
from data.collector import DEFAULT_TICKERS
from models.agent import PPOAgent
from portfolio.baselines import equal_weight_allocation
from portfolio.risk_engine import project_to_bounded_simplex

CLEAN_DATA_PATH = Path("data/processed/clean_prices.csv")
REGIMES_PATH = Path("data/features/market_regimes.csv")
RESULTS_CSV_PATH = Path("data/research_results/experiment_results.csv")
MODEL_REGIME_PATH = Path("models/ppo_portfolio.zip")
MODEL_NOREGIME_PATH = Path("models/ppo_portfolio_no_regime.zip")

RISK_CAPS = {
    "conservative": 0.25,
    "moderate": 0.35,
    "aggressive": 0.45,
}

app = FastAPI(
    title="Multi-Objective Portfolio Optimization API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

bridge = VirtualTradingBridge()


def _load_prices() -> pd.DataFrame:
    if not CLEAN_DATA_PATH.exists():
        raise HTTPException(status_code=404, detail="clean_prices.csv not found. Run data pipeline first.")
    return pd.read_csv(CLEAN_DATA_PATH, index_col=0, parse_dates=True)


def _load_regimes() -> pd.DataFrame | None:
    if not REGIMES_PATH.exists():
        return None
    return pd.read_csv(REGIMES_PATH, index_col=0, parse_dates=True)


def _load_metrics() -> List[Dict[str, Any]]:
    if not RESULTS_CSV_PATH.exists():
        return []
    df = pd.read_csv(RESULTS_CSV_PATH)
    return df.to_dict(orient="records")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": MODEL_REGIME_PATH.exists() or MODEL_NOREGIME_PATH.exists(),
        "assets": DEFAULT_TICKERS,
        "simulator": bridge.health(),
    }


@app.get("/simulator/status")
def simulator_status() -> Dict[str, Any]:
    return bridge.health()


@app.get("/assets")
def assets() -> Dict[str, Any]:
    prices = _load_prices()
    rets = prices.pct_change().dropna()
    vol_20d = rets.tail(20).std() * np.sqrt(252.0)
    latest_prices = prices.iloc[-1]
    items = [
        {
            "ticker": col,
            "latest_price": round(float(latest_prices[col]), 2),
            "volatility_20d": round(float(vol_20d[col]), 4),
        }
        for col in prices.columns
    ]
    return {"assets": items, "as_of": str(prices.index[-1].date())}


@app.get("/market-status")
def market_status() -> Dict[str, Any]:
    regimes = _load_regimes()
    if regimes is None or regimes.empty:
        return {"latest_regime": "UNCLASSIFIED", "annualised_volatility": None, "distribution": {}}
    latest = regimes.iloc[-1]
    dist = regimes["regime"].value_counts().to_dict()
    return {
        "as_of": str(regimes.index[-1].date()),
        "latest_regime": str(latest["regime"]),
        "annualised_volatility": round(float(latest["avg_volatility"]), 4)
        if pd.notna(latest["avg_volatility"])
        else None,
        "distribution": {str(k): int(v) for k, v in dist.items()},
    }


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    return {"results": _load_metrics()}


@app.post("/portfolio/generate", response_model=PortfolioGenerateResponse)
def generate_portfolio(req: PortfolioGenerateRequest) -> PortfolioGenerateResponse:
    prices = _load_prices()
    tickers = req.assets if req.assets else list(prices.columns)
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Unknown tickers: {missing}")

    sub_prices = prices[tickers]
    regimes = _load_regimes()
    latest_regime = str(regimes.iloc[-1]["regime"]) if regimes is not None and not regimes.empty else "UNCLASSIFIED"

    cap = RISK_CAPS[req.risk_profile]
    if req.enforce_35_cap:
        cap = min(cap, 0.35)

    n_assets = len(tickers)
    if n_assets * cap < 1.0:
        cap = 1.0 / n_assets

    model_path = MODEL_REGIME_PATH if req.use_regime else MODEL_NOREGIME_PATH
    if model_path.exists() and n_assets == len(DEFAULT_TICKERS):
        rets = sub_prices.pct_change().fillna(0.0)
        r_t = rets.iloc[-1].to_numpy(dtype=float)
        sigma_t = (rets.tail(20).std().fillna(0.0) * np.sqrt(252.0)).to_numpy(dtype=float)
        parts = [r_t, sigma_t]
        if req.use_regime:
            z = np.zeros(3, dtype=float)
            if regimes is not None and not regimes.empty:
                rid = int(regimes.iloc[-1]["regime_id"])
                if rid in (0, 1, 2):
                    z[rid] = 1.0
            parts.append(z)
        parts.append(equal_weight_allocation(n_assets))
        parts.append(np.array([0.0], dtype=float))
        obs = np.concatenate(parts).astype(np.float32)
        agent = PPOAgent(model_path, upper_bound=cap)
        weights_arr = agent.predict_weights(obs, upper_bound=cap)
    else:
        weights_arr = project_to_bounded_simplex(
            equal_weight_allocation(n_assets),
            lower_bound=min(0.02, 1.0 / n_assets),
            upper_bound=cap,
        )

    weights_dict = {t: round(float(w), 6) for t, w in zip(tickers, weights_arr)}
    execution = None
    if req.execute_virtual:
        latest_px = {t: float(sub_prices[t].iloc[-1]) for t in tickers}
        execution = bridge.rebalance(req.capital, weights_dict, latest_px, fee_bps=10.0)

    return PortfolioGenerateResponse(
        weights=weights_dict,
        capital=req.capital,
        risk_profile=req.risk_profile,
        position_cap=cap,
        regime=latest_regime,
        execution=execution,
        metrics=_load_metrics(),
    )
