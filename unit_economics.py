"""Unit Economics, Model-Harness Tiering & Cash Revenue Simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class PricingParams:
    deliverable_price_usd: float = 250.0
    saas_price_usd: float = 149.0
    frontier_rate_per_1m: float = 15.0
    nano_rate_per_1m: float = 0.50
    human_hourly_rate_usd: float = 100.0
    baseline_tokens_per_task: int = 41_119


def simulate_deliverable_economics(params: PricingParams, nano_share: float = 0.85) -> List[Dict[str, object]]:
    """Compares Naive Frontier, Frontier + Cache/Defer, and Evolved Nano + HarnessOpt."""
    frontier_share = 1.0 - nano_share

    # 1. Naive Frontier (15x multi-agent multiplier, 45 min audit)
    naive_tokens = int(params.baseline_tokens_per_task * 15)
    naive_api = (naive_tokens / 1e6) * params.frontier_rate_per_1m
    naive_labor = (45.0 / 60.0) * params.human_hourly_rate_usd
    naive_cogs = naive_api + naive_labor

    # 2. Frontier + Cache/Defer (-40% prompt tokens, 25 min audit)
    opt_tokens = int(naive_tokens * 0.60)
    opt_api = (opt_tokens / 1e6) * params.frontier_rate_per_1m * 0.60  # cache discount
    opt_labor = (25.0 / 60.0) * params.human_hourly_rate_usd
    opt_cogs = opt_api + opt_labor

    # 3. Evolved Nano + HarnessOpt (plugin reuse savings + nano routing, 10 min audit)
    evolved_tokens = int((naive_tokens * 0.60) - 110_351)  # 5-task plugin reuse savings
    evolved_tokens = max(evolved_tokens, 50_000)
    blended_rate = nano_share * params.nano_rate_per_1m + frontier_share * params.frontier_rate_per_1m
    evolved_api = (evolved_tokens / 1e6) * blended_rate
    evolved_labor = (10.0 / 60.0) * params.human_hourly_rate_usd
    evolved_cogs = evolved_api + evolved_labor

    rows = []
    for name, toks, api, labor, cogs, mins in [
        ("Naive Frontier (15x)", naive_tokens, naive_api, naive_labor, naive_cogs, 45),
        ("Frontier + Defer & Cache", opt_tokens, opt_api, opt_labor, opt_cogs, 25),
        (f"Evolved Nano ({int(nano_share*100)}% Nano)", evolved_tokens, evolved_api, evolved_labor, evolved_cogs, 10),
    ]:
        gross_profit = params.deliverable_price_usd - cogs
        margin_pct = (gross_profit / max(params.deliverable_price_usd, 1e-6)) * 100.0
        monthly_capacity = int((40 * 60) / mins)  # 40h/mo operator audit budget
        rows.append(
            {
                "Architecture": name,
                "Tokens / Task": toks,
                "API COGS ($)": round(api, 2),
                "Audit Labor ($)": round(labor, 2),
                "Total COGS ($)": round(cogs, 2),
                "Gross Profit ($)": round(gross_profit, 2),
                "Gross Margin (%)": round(margin_pct, 1),
                "40h/mo Capacity (Tasks)": monthly_capacity,
                "Est. Monthly Cash Profit ($)": round(gross_profit * monthly_capacity, 0),
            }
        )
    return rows


def simulate_saas_margins(params: PricingParams, nano_share: float = 0.85) -> List[Dict[str, object]]:
    """Simulates monthly SaaS gross margin across task volumes (20..120 tasks/mo)."""
    deliverables = simulate_deliverable_economics(params, nano_share=nano_share)
    api_naive = deliverables[0]["API COGS ($)"]
    api_opt = deliverables[1]["API COGS ($)"]
    api_evolved = deliverables[2]["API COGS ($)"]

    results = []
    for tasks_mo in [20, 40, 60, 80, 100, 120]:
        results.append(
            {
                "Tasks / Month": tasks_mo,
                "Naive Frontier Margin (%)": round(((params.saas_price_usd - tasks_mo * api_naive) / params.saas_price_usd) * 100, 1),
                "Frontier + Cache Margin (%)": round(((params.saas_price_usd - tasks_mo * api_opt) / params.saas_price_usd) * 100, 1),
                "Evolved Nano Margin (%)": round(((params.saas_price_usd - tasks_mo * api_evolved) / params.saas_price_usd) * 100, 1),
            }
        )
    return results
