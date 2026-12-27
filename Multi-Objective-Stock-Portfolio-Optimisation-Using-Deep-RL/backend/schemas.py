"""Pydantic schemas for the portfolio optimization REST API."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class PortfolioGenerateRequest(BaseModel):
    capital: float = Field(default=1_000_000.0, gt=0)
    risk_profile: Literal["conservative", "moderate", "aggressive"] = "moderate"
    assets: Optional[List[str]] = None
    use_regime: bool = True
    enforce_35_cap: bool = True
    execute_virtual: bool = True


class PortfolioGenerateResponse(BaseModel):
    weights: Dict[str, float]
    capital: float
    risk_profile: str
    position_cap: float
    regime: str
    execution: Optional[Dict[str, Any]] = None
    metrics: List[Dict[str, Any]] = []
