"""
Business Insights Module
===========================
Translates raw analytics + forecasts into actionable business-facing
insights: top sellers, revenue forecasts, growth opportunities, demand
trends, seasonal insights, inventory recommendations, and basic risk flags.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.eda.analysis import SalesEDA
from src.utils.logger import get_logger

logger = get_logger(__name__)


class BusinessInsightsGenerator:
    def __init__(self, clean_df: pd.DataFrame, forecast_df: pd.DataFrame | None = None):
        self.df = clean_df.copy()
        self.df["sales_date"] = pd.to_datetime(self.df["sales_date"])
        self.forecast_df = forecast_df.copy() if forecast_df is not None else None
        self.eda = SalesEDA(self.df)

    def generate(self) -> dict:
        return {
            "top_selling_products": self._top_products(),
            "revenue_forecast_summary": self._revenue_forecast_summary(),
            "growth_opportunities": self._growth_opportunities(),
            "demand_trends": self._demand_trends(),
            "seasonal_demand_insights": self._seasonal_insights(),
            "inventory_recommendations": self._inventory_recommendations(),
            "risk_analysis": self._risk_analysis(),
        }

    # ── Top sellers ──────────────────────────────────────
    def _top_products(self, n: int = 5) -> list[dict]:
        perf = self.eda.product_performance(top_n=n)
        return perf[["product_id", "product_name", "category", "total_revenue", "total_quantity"]].to_dict(
            orient="records"
        )

    # ── Revenue forecast summary ─────────────────────────
    def _revenue_forecast_summary(self) -> dict:
        if self.forecast_df is None or self.forecast_df.empty:
            return {}
        f = self.forecast_df
        return {
            "horizon_days": len(f),
            "total_predicted_revenue": round(float(f["predicted_sales"].sum()), 2),
            "avg_daily_predicted_revenue": round(float(f["predicted_sales"].mean()), 2),
            "avg_confidence_score": round(float(f["confidence_score"].mean()), 4),
        }

    # ── Growth opportunities ─────────────────────────────
    def _growth_opportunities(self) -> list[dict]:
        cat_perf = (
            self.df.groupby("category")
            .agg(total_revenue=("revenue", "sum"), total_qty=("quantity_sold", "sum"))
            .reset_index()
        )
        # Recent 90-day momentum vs. prior 90-day momentum per category
        cutoff = self.df["sales_date"].max()
        recent = self.df[self.df["sales_date"] > cutoff - pd.Timedelta(days=90)]
        prior = self.df[
            (self.df["sales_date"] <= cutoff - pd.Timedelta(days=90))
            & (self.df["sales_date"] > cutoff - pd.Timedelta(days=180))
        ]
        recent_rev = recent.groupby("category")["revenue"].sum()
        prior_rev = prior.groupby("category")["revenue"].sum()
        momentum = ((recent_rev - prior_rev) / prior_rev.replace(0, np.nan) * 100).dropna()
        momentum = momentum.sort_values(ascending=False)

        opportunities = []
        for category, pct in momentum.head(3).items():
            opportunities.append(
                {
                    "category": category,
                    "90_day_growth_pct": round(float(pct), 2),
                    "recommendation": (
                        f"'{category}' grew {pct:.1f}% over the last 90 days vs. the prior "
                        f"period — consider increasing marketing spend and stock allocation."
                    ),
                }
            )
        return opportunities

    # ── Demand trends ─────────────────────────────────────
    def _demand_trends(self) -> dict:
        trend = self.eda.sales_trend(freq="W")
        if len(trend) < 8:
            return {}
        recent_avg = trend["revenue"].tail(4).mean()
        prior_avg = trend["revenue"].iloc[-8:-4].mean()
        change_pct = (recent_avg - prior_avg) / prior_avg * 100 if prior_avg else 0
        direction = "increasing" if change_pct > 1 else ("decreasing" if change_pct < -1 else "stable")
        return {
            "direction": direction,
            "last_4_week_avg_revenue": round(float(recent_avg), 2),
            "prior_4_week_avg_revenue": round(float(prior_avg), 2),
            "change_pct": round(float(change_pct), 2),
        }

    # ── Seasonal demand insights ─────────────────────────
    def _seasonal_insights(self) -> dict:
        patterns = self.eda.seasonal_patterns()
        return {
            "peak_month": patterns["peak_month"],
            "lowest_month": patterns["lowest_month"],
            "peak_day_of_week": patterns["peak_day_of_week"],
            "note": (
                f"Demand peaks in {patterns['peak_month']} and is weakest in "
                f"{patterns['lowest_month']}; plan inventory and staffing accordingly."
            ),
        }

    # ── Inventory recommendations ────────────────────────
    def _inventory_recommendations(self) -> list[dict]:
        recs = []
        recent = self.df[self.df["sales_date"] > self.df["sales_date"].max() - pd.Timedelta(days=30)]
        velocity = (
            recent.groupby(["product_id", "product_name"])["quantity_sold"]
            .mean()
            .sort_values(ascending=False)
        )
        fast_movers = velocity.head(3)
        slow_movers = velocity.tail(3)

        for (pid, pname), avg_qty in fast_movers.items():
            recs.append(
                {
                    "product_id": pid,
                    "product_name": pname,
                    "avg_daily_units": round(float(avg_qty), 1),
                    "recommendation": "Fast-moving — maintain higher safety stock to avoid stockouts.",
                }
            )
        for (pid, pname), avg_qty in slow_movers.items():
            recs.append(
                {
                    "product_id": pid,
                    "product_name": pname,
                    "avg_daily_units": round(float(avg_qty), 1),
                    "recommendation": "Slow-moving — consider promotions or reduced reorder quantity.",
                }
            )
        return recs

    # ── Risk analysis ─────────────────────────────────────
    def _risk_analysis(self) -> list[dict]:
        risks = []
        cat_share = self.df.groupby("category")["revenue"].sum()
        cat_share_pct = cat_share / cat_share.sum() * 100
        top_cat = cat_share_pct.idxmax()
        if cat_share_pct.max() > 40:
            risks.append(
                {
                    "type": "revenue_concentration",
                    "severity": "medium",
                    "detail": (
                        f"'{top_cat}' accounts for {cat_share_pct.max():.1f}% of total revenue — "
                        f"high dependency on a single category."
                    ),
                }
            )

        # Volatility risk: coefficient of variation on weekly revenue
        weekly = self.eda.sales_trend(freq="W")["revenue"]
        if len(weekly) > 4 and weekly.mean() > 0:
            cv = weekly.std() / weekly.mean()
            if cv > 0.35:
                risks.append(
                    {
                        "type": "demand_volatility",
                        "severity": "medium" if cv < 0.5 else "high",
                        "detail": f"Weekly revenue coefficient of variation is {cv:.2f} — demand is volatile, consider buffer stock.",
                    }
                )

        if not risks:
            risks.append(
                {"type": "none_detected", "severity": "low", "detail": "No significant risk patterns detected in current data."}
            )
        return risks
