"""
Anomaly Detection & Demand Spike Prediction Module
=====================================================
Detects unusual sales events using multiple complementary approaches:

  1. IQR fence         — fast, interpretable, per-product bounds
  2. Z-score           — global statistical outliers
  3. Isolation Forest  — unsupervised ML, catches multi-feature anomalies
  4. CUSUM             — sequential change-point detection (demand spikes /
                         drops that sustain more than 1 day)

Each detector emits an `anomaly_score` (0–1) and a `label` (normal /
spike / drop / structural_break).  Results are combined into a unified
DataFrame that the API and dashboard can render.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class AnomalyResult:
    date: str
    actual: float
    zscore: float
    iqr_flag: bool
    isolation_score: float   # raw Isolation Forest score (lower = more anomalous)
    cusum_flag: bool
    anomaly_score: float     # 0–1 composite
    label: str               # normal | spike | drop | structural_break

    def to_dict(self) -> dict:
        return {
            "date": self.date,
            "actual": round(self.actual, 2),
            "zscore": round(self.zscore, 4),
            "iqr_flag": self.iqr_flag,
            "isolation_score": round(self.isolation_score, 4),
            "cusum_flag": self.cusum_flag,
            "anomaly_score": round(self.anomaly_score, 4),
            "label": self.label,
        }


class AnomalyDetector:
    """
    Detects anomalies in a daily revenue time series.

    Parameters
    ----------
    contamination : float
        Expected fraction of anomalies in the dataset (Isolation Forest
        hyperparameter).  0.05 = ~5% of days are flagged.
    cusum_threshold : float
        CUSUM control limit in units of σ.  4.0 is a standard industrial
        setting; lower values = more sensitive.
    """

    def __init__(self, contamination: float = 0.05, cusum_threshold: float = 4.0):
        self.contamination = contamination
        self.cusum_threshold = cusum_threshold

    # ── Public API ───────────────────────────────────────
    def detect(self, daily_df: pd.DataFrame, target_col: str = "revenue") -> pd.DataFrame:
        """
        Parameters
        ----------
        daily_df : pd.DataFrame
            Aggregated daily time series with `sales_date` and `target_col`.
        target_col : str
            Column to run anomaly detection on.

        Returns
        -------
        pd.DataFrame with one row per day and anomaly metadata columns appended.
        """
        df = daily_df.copy()
        df["sales_date"] = pd.to_datetime(df["sales_date"])
        df = df.sort_values("sales_date").reset_index(drop=True)
        y = df[target_col].values.astype(float)

        df["_zscore"] = self._zscore(y)
        df["_iqr_flag"] = self._iqr_flag(y)
        df["_iso_score"] = self._isolation_forest(df, target_col)
        df["_cusum_flag"] = self._cusum(y)
        df["anomaly_score"] = self._composite_score(df)
        df["label"] = self._label(df, y)

        result = df[
            ["sales_date", target_col,
             "_zscore", "_iqr_flag", "_iso_score", "_cusum_flag",
             "anomaly_score", "label"]
        ].rename(columns={
            "_zscore": "zscore",
            "_iqr_flag": "iqr_flag",
            "_iso_score": "isolation_score",
            "_cusum_flag": "cusum_flag",
        })

        n_anomalies = (result["anomaly_score"] >= 0.5).sum()
        logger.info(
            f"Anomaly detection complete: {n_anomalies}/{len(result)} days flagged "
            f"(score ≥ 0.50)"
        )
        return result

    def summary(self, result_df: pd.DataFrame) -> dict:
        anomalies = result_df[result_df["anomaly_score"] >= 0.5]
        return {
            "total_days_analysed": len(result_df),
            "anomalies_detected": len(anomalies),
            "anomaly_rate_pct": round(len(anomalies) / max(len(result_df), 1) * 100, 2),
            "label_counts": anomalies["label"].value_counts().to_dict(),
            "highest_score_date": str(
                pd.to_datetime(result_df.loc[result_df["anomaly_score"].idxmax(), "sales_date"]).date()
            ),
            "top_anomalies": anomalies.sort_values("anomaly_score", ascending=False)
            .head(5)
            .apply(
                lambda r: {
                    "date": str(pd.to_datetime(r["sales_date"]).date()),
                    "revenue": round(r[result_df.columns[1]], 2),
                    "score": round(r["anomaly_score"], 4),
                    "label": r["label"],
                },
                axis=1,
            )
            .tolist(),
        }

    # ── Detectors ────────────────────────────────────────
    def _zscore(self, y: np.ndarray) -> np.ndarray:
        mu, sigma = y.mean(), y.std()
        if sigma == 0:
            return np.zeros(len(y))
        return (y - mu) / sigma

    def _iqr_flag(self, y: np.ndarray) -> np.ndarray:
        q1, q3 = np.percentile(y, 25), np.percentile(y, 75)
        iqr = q3 - q1
        lower, upper = q1 - 3.0 * iqr, q3 + 3.0 * iqr
        return (y < lower) | (y > upper)

    def _isolation_forest(self, df: pd.DataFrame, target_col: str) -> np.ndarray:
        # Build a small feature matrix: revenue + rolling features if available
        feature_cols = [target_col]
        for c in ("rolling_mean_7", "rolling_std_7", "lag_1"):
            if c in df.columns:
                feature_cols.append(c)

        X = df[feature_cols].fillna(df[feature_cols].median()).values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        iso = IsolationForest(
            n_estimators=200,
            contamination=self.contamination,
            random_state=42,
            n_jobs=-1,
        )
        iso.fit(X_scaled)
        # score_samples returns negative values; flip so higher = more anomalous
        raw_scores = -iso.score_samples(X_scaled)
        # Normalise to [0, 1]
        s_min, s_max = raw_scores.min(), raw_scores.max()
        if s_max > s_min:
            return (raw_scores - s_min) / (s_max - s_min)
        return np.zeros(len(raw_scores))

    def _cusum(self, y: np.ndarray) -> np.ndarray:
        """One-sided CUSUM for both upward (spike) and downward (drop) shifts."""
        mu, sigma = y.mean(), y.std()
        if sigma == 0:
            return np.zeros(len(y), dtype=bool)

        k = 0.5  # allowance (half a σ)
        h = self.cusum_threshold * sigma

        cusum_up = np.zeros(len(y))
        cusum_down = np.zeros(len(y))
        for i in range(1, len(y)):
            cusum_up[i] = max(0, cusum_up[i - 1] + (y[i] - mu) - k * sigma)
            cusum_down[i] = max(0, cusum_down[i - 1] - (y[i] - mu) - k * sigma)

        return (cusum_up > h) | (cusum_down > h)

    # ── Score aggregation ─────────────────────────────────
    def _composite_score(self, df: pd.DataFrame) -> np.ndarray:
        """Weighted combination of the four detector signals."""
        z_score = np.minimum(np.abs(df["_zscore"].values) / 4.0, 1.0)
        iqr_score = df["_iqr_flag"].values.astype(float)
        iso_score = df["_iso_score"].values
        cusum_score = df["_cusum_flag"].values.astype(float)
        return np.clip(
            0.25 * z_score + 0.25 * iqr_score + 0.30 * iso_score + 0.20 * cusum_score,
            0.0,
            1.0,
        )

    def _label(self, df: pd.DataFrame, y: np.ndarray) -> list[str]:
        mu = y.mean()
        labels = []
        for i, row in df.iterrows():
            score = row["anomaly_score"]
            if score < 0.5:
                labels.append("normal")
            elif row["_cusum_flag"] and y[i] > mu * 1.5:
                labels.append("structural_break")
            elif y[i] > mu * 1.3:
                labels.append("spike")
            elif y[i] < mu * 0.6:
                labels.append("drop")
            else:
                labels.append("anomaly")
        return labels
