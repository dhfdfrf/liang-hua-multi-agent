from __future__ import annotations

from typing import Any, Dict


def build_basic_strategy_snapshot(materials: Dict[str, Any]) -> Dict[str, Any]:
    price = materials.get("price_context", {}) or {}
    risk = materials.get("a_share_risk_snapshot", {}) or {}
    ret_5d = float(price.get("ret_5d") or 0.0)
    ret_20d = float(price.get("ret_20d") or 0.0)
    vol_20 = float(price.get("vol_20") or 0.0)

    veto_flags = []
    if risk.get("is_st"):
        veto_flags.append("ST")
    if risk.get("performance_warning"):
        veto_flags.append("performance_warning")
    if risk.get("audit_risk"):
        veto_flags.append("audit_risk")
    if risk.get("reduction_risk"):
        veto_flags.append("shareholder_reduction")

    trend = "up" if ret_5d > 0 and ret_20d > 0 else "weak" if ret_5d < 0 and ret_20d < 0 else "mixed"
    return {
        "trend": trend,
        "ret_5d": ret_5d,
        "ret_20d": ret_20d,
        "vol_20": vol_20,
        "veto_flags": veto_flags,
        "position_bias": "avoid" if veto_flags else "candidate",
    }
