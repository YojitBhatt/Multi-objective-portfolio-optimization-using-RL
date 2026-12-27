"""REST client bridge for the Java 17 Virtual Trading Simulator with native Python fallback."""

import time
from typing import Any, Dict, List
import requests


class VirtualTradingBridge:
    """Communicates with the Java SimulatorServer or falls back to an in-memory Python ledger."""

    def __init__(self, base_url: str = "http://localhost:8088", timeout: float = 1.5) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._python_cash = 1_000_000.0
        self._python_holdings: Dict[str, float] = {}
        self._python_log: List[Dict[str, Any]] = []

    def health(self) -> Dict[str, Any]:
        """Check Java simulator reachability and latency."""
        t0 = time.perf_counter()
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=self.timeout)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.ok:
                data = resp.json()
                data["reachable"] = True
                data["latency_ms"] = latency_ms
                data["mode"] = "java"
                return data
        except Exception:
            pass
        return {
            "status": "fallback",
            "reachable": False,
            "latency_ms": None,
            "mode": "python-fallback",
        }

    def reset(self, initial_capital: float = 1_000_000.0) -> Dict[str, Any]:
        """Reset virtual trading account."""
        try:
            resp = requests.post(
                f"{self.base_url}/reset",
                json={"capital": initial_capital},
                timeout=self.timeout,
            )
            if resp.ok:
                return resp.json()
        except Exception:
            pass
        self._python_cash = float(initial_capital)
        self._python_holdings = {}
        self._python_log = []
        return {"status": "reset", "mode": "python-fallback", "cash": self._python_cash}

    def rebalance(
        self,
        capital: float,
        weights: Dict[str, float],
        prices: Dict[str, float],
        fee_bps: float = 10.0,
    ) -> Dict[str, Any]:
        """Execute virtual rebalance orders and return fills, fees, and remaining cash."""
        payload = {
            "capital": capital,
            "weights": weights,
            "prices": prices,
            "fee_bps": fee_bps,
        }
        try:
            resp = requests.post(
                f"{self.base_url}/rebalance",
                json=payload,
                timeout=self.timeout,
            )
            if resp.ok:
                data = resp.json()
                data["mode"] = "java"
                return data
        except Exception:
            pass

        # Native Python fallback matching the 10 bps fee model
        fee_rate = fee_bps / 10_000.0
        fills = []
        total_fees = 0.0
        allocated_value = 0.0

        for ticker, w in weights.items():
            px = float(prices.get(ticker, 100.0))
            target_val = capital * float(w)
            fee = target_val * fee_rate
            net_val = max(0.0, target_val - fee)
            shares = net_val / px if px > 0 else 0.0
            self._python_holdings[ticker] = shares
            total_fees += fee
            allocated_value += net_val
            fills.append(
                {
                    "ticker": ticker,
                    "side": "BUY",
                    "shares": round(shares, 4),
                    "price": round(px, 2),
                    "fee": round(fee, 2),
                }
            )

        self._python_cash = max(0.0, capital - allocated_value - total_fees)
        record = {
            "mode": "python-fallback",
            "fills": fills,
            "total_fees": round(total_fees, 2),
            "cash_balance": round(self._python_cash, 2),
        }
        self._python_log.append(record)
        return record
