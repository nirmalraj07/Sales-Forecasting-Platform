"""
Visualization Components
==========================
Generates all charts required by the spec:
  - Sales Trend Line Chart
  - Monthly Revenue Chart
  - Product Sales Comparison
  - Seasonal Analysis
  - Forecast vs Actual Comparison
  - Feature Importance Graph
  - Correlation Heatmap

Static PNGs (Matplotlib/Seaborn) are saved to `settings.FIGURES_DIR` for
reports/README embedding. Plotly figures are returned as JSON so the
FastAPI layer / dashboard can render them interactively in the browser.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from src.config import settings
from src.eda.analysis import SalesEDA
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Tokyo-Night inspired dark palette for static charts
sns.set_theme(style="darkgrid")
TOKYO_BG = "#1a1b26"
TOKYO_PANEL = "#24283b"
TOKYO_FG = "#c0caf5"
TOKYO_ACCENT = ["#7aa2f7", "#bb9af7", "#9ece6a", "#e0af68", "#f7768e", "#2ac3de"]

plt.rcParams.update({
    "figure.facecolor": TOKYO_BG,
    "axes.facecolor": TOKYO_PANEL,
    "axes.edgecolor": TOKYO_FG,
    "axes.labelcolor": TOKYO_FG,
    "text.color": TOKYO_FG,
    "xtick.color": TOKYO_FG,
    "ytick.color": TOKYO_FG,
    "grid.color": "#3b4261",
    "axes.titleweight": "bold",
    "font.size": 10,
})


class SalesVisualizer:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.df["sales_date"] = pd.to_datetime(self.df["sales_date"])
        self.eda = SalesEDA(self.df)
        self.fig_dir: Path = settings.FIGURES_DIR

    # ── 1. Sales trend line chart ───────────────────────
    def sales_trend_chart(self, freq: str = "D", save: bool = True) -> str:
        trend = self.eda.sales_trend(freq=freq)
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(trend["sales_date"], trend["revenue"], color=TOKYO_ACCENT[0], linewidth=1.6)
        ax.fill_between(trend["sales_date"], trend["revenue"], color=TOKYO_ACCENT[0], alpha=0.15)
        ax.set_title("Sales Revenue Trend")
        ax.set_xlabel("Date")
        ax.set_ylabel("Revenue ($)")
        fig.tight_layout()
        return self._save(fig, "sales_trend_line_chart.png", save)

    # ── 2. Monthly revenue chart ─────────────────────────
    def monthly_revenue_chart(self, save: bool = True) -> str:
        growth = self.eda.revenue_growth()
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(
            growth["sales_date"].dt.strftime("%Y-%m"),
            growth["revenue"],
            color=TOKYO_ACCENT[2],
        )
        ax.set_title("Monthly Revenue")
        ax.set_xlabel("Month")
        ax.set_ylabel("Revenue ($)")
        plt.xticks(rotation=75, fontsize=7)
        fig.tight_layout()
        return self._save(fig, "monthly_revenue_chart.png", save)

    # ── 3. Product sales comparison ─────────────────────
    def product_comparison_chart(self, top_n: int = 10, save: bool = True) -> str:
        perf = self.eda.product_performance(top_n=top_n)
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.barh(perf["product_name"], perf["total_revenue"], color=TOKYO_ACCENT[1])
        ax.invert_yaxis()
        ax.set_title(f"Top {top_n} Products by Revenue")
        ax.set_xlabel("Total Revenue ($)")
        fig.tight_layout()
        return self._save(fig, "product_sales_comparison.png", save)

    # ── 4. Seasonal analysis ─────────────────────────────
    def seasonal_analysis_chart(self, save: bool = True) -> str:
        patterns = self.eda.seasonal_patterns()
        months = list(patterns["monthly_revenue"].keys())
        values = list(patterns["monthly_revenue"].values())

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].plot(months, values, marker="o", color=TOKYO_ACCENT[3])
        axes[0].set_title("Revenue by Month (Seasonality)")
        axes[0].tick_params(axis="x", rotation=45)

        dow = patterns["day_of_week_revenue"]
        axes[1].bar(list(dow.keys()), list(dow.values()), color=TOKYO_ACCENT[5])
        axes[1].set_title("Revenue by Day of Week")
        axes[1].tick_params(axis="x", rotation=45)

        fig.tight_layout()
        return self._save(fig, "seasonal_analysis.png", save)

    # ── 5. Forecast vs actual comparison ────────────────
    def forecast_vs_actual_chart(
        self, dates, actual, predicted, title="Forecast vs Actual", save: bool = True
    ) -> str:
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(dates, actual, label="Actual", color=TOKYO_ACCENT[0], linewidth=1.8)
        ax.plot(dates, predicted, label="Predicted", color=TOKYO_ACCENT[4], linewidth=1.8, linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Date")
        ax.set_ylabel("Revenue ($)")
        ax.legend()
        fig.tight_layout()
        return self._save(fig, "forecast_vs_actual.png", save)

    # ── 6. Feature importance graph ─────────────────────
    def feature_importance_chart(
        self, feature_names, importances, top_n: int = 15, save: bool = True
    ) -> str:
        s = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(top_n)
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(s.index[::-1], s.values[::-1], color=TOKYO_ACCENT[2])
        ax.set_title("Feature Importance (Best Model)")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        return self._save(fig, "feature_importance.png", save)

    # ── 7. Correlation heatmap ──────────────────────────
    def correlation_heatmap(self, featured_df: pd.DataFrame | None = None, save: bool = True) -> str:
        corr = self.eda.correlation_matrix(featured_df=featured_df)
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            corr, cmap="mako", center=0, ax=ax,
            cbar_kws={"label": "Correlation"}, linewidths=0.3, linecolor=TOKYO_BG,
        )
        ax.set_title("Feature Correlation Heatmap")
        fig.tight_layout()
        return self._save(fig, "correlation_heatmap.png", save)

    # ── helpers ──────────────────────────────────────────
    def _save(self, fig, filename: str, save: bool) -> str:
        path = str(self.fig_dir / filename)
        if save:
            fig.savefig(path, dpi=130, facecolor=TOKYO_BG)
            logger.info(f"Saved chart: {path}")
        plt.close(fig)
        return path


# ── Interactive Plotly versions (used by the dashboard / API) ───────────
def plotly_sales_trend(trend_df: pd.DataFrame) -> dict:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trend_df["sales_date"], y=trend_df["revenue"],
            mode="lines", fill="tozeroy", name="Revenue",
            line=dict(color="#7aa2f7", width=2),
        )
    )
    fig.update_layout(
        template="plotly_dark", title="Sales Revenue Trend",
        paper_bgcolor="#1a1b26", plot_bgcolor="#1a1b26",
    )
    return fig.to_dict()


def plotly_forecast_vs_actual(dates, actual, predicted, lower=None, upper=None) -> dict:
    fig = go.Figure()
    if lower is not None and upper is not None:
        fig.add_trace(go.Scatter(x=dates, y=upper, line=dict(width=0), showlegend=False))
        fig.add_trace(
            go.Scatter(
                x=dates, y=lower, fill="tonexty", fillcolor="rgba(122,162,247,0.15)",
                line=dict(width=0), name="Confidence Interval",
            )
        )
    fig.add_trace(go.Scatter(x=dates, y=actual, name="Actual", line=dict(color="#9ece6a", width=2)))
    fig.add_trace(
        go.Scatter(x=dates, y=predicted, name="Predicted", line=dict(color="#f7768e", width=2, dash="dash"))
    )
    fig.update_layout(template="plotly_dark", title="Forecast vs Actual", paper_bgcolor="#1a1b26", plot_bgcolor="#1a1b26")
    return fig.to_dict()
