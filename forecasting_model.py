"""
Clinical Trial Forecasting Agent — Forecasting Models

Provides two complementary forecasting approaches:
  1. SARIMA (statsmodels) — enrollment time series per trial
  2. Gradient Boosting (scikit-learn) — Rx demand with contextual features

Also includes utility functions for growth analysis and trial summaries
that are exposed as tools to the LLM agent.
"""

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.preprocessing import LabelEncoder
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature Engineering
# ---------------------------------------------------------------------------

def engineer_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract temporal and categorical features for ML models.

    Uses cyclical sin/cos encoding for month so the model understands
    that month 12 and month 1 are adjacent (avoids ordinal discontinuity).
    """
    df = df.copy()

    # Cyclical month encoding
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Quarter (1–4)
    if "observation_date" in df.columns:
        df["quarter"] = pd.to_datetime(df["observation_date"]).dt.quarter
    else:
        df["quarter"] = ((df["month"] - 1) // 3) + 1

    # Trial maturity: 0 at start → 1 at end (relative age)
    max_months = df["months_since_start"].max()
    df["trial_maturity"] = df["months_since_start"] / (max_months + 1)

    # Phase as an ordinal integer (Phase I=1, ..., Phase IV=4)
    phase_map = {"Phase I": 1, "Phase II": 2, "Phase III": 3, "Phase IV": 4}
    df["phase_numeric"] = df["trial_phase"].map(phase_map).fillna(2)

    # Encode region and therapeutic area as integers
    le_region = LabelEncoder()
    le_ta = LabelEncoder()
    df["region_encoded"] = le_region.fit_transform(df["region"])
    df["ta_encoded"] = le_ta.fit_transform(df["therapeutic_area"])

    return df


# ---------------------------------------------------------------------------
# Enrollment Forecasting — SARIMA
# ---------------------------------------------------------------------------

def forecast_enrollment(
    df: pd.DataFrame,
    trial_id: str,
    region: Optional[str] = None,
    periods_ahead: int = 6,
) -> dict:
    """
    Forecast monthly patient enrollment for a specific trial using SARIMA.

    SARIMA(2,1,1)(1,0,1,12) captures the autoregressive structure of
    enrollment series plus the seasonal component from annual calendar
    effects (slower enrollment in holiday months, faster in Q2–Q3).

    If SARIMA fitting fails (short series, non-convergence), falls back
    to a 6-month moving average extrapolation.

    Args:
        df: Full clinical trial dataset.
        trial_id: Target clinical trial ID.
        region: Restrict to a specific region. Aggregates all if None.
        periods_ahead: Months to forecast (capped at 24 for reliability).

    Returns:
        Dict with historical stats, forecast values, and confidence intervals.
    """
    periods_ahead = min(periods_ahead, 24)

    mask = df["clinical_trial_id"] == trial_id
    if region:
        mask &= df["region"] == region

    trial_df = df[mask].sort_values("months_since_start")

    if trial_df.empty:
        return {"error": f"Trial '{trial_id}' not found in the dataset."}

    if region is None:
        # Aggregate enrollment across all regions for a total-trial view
        series = (
            trial_df.groupby("months_since_start")["patient_enrollment"]
            .sum()
            .values
        )
    else:
        series = trial_df["patient_enrollment"].values

    if len(series) < 12:
        return {
            "error": (
                f"Trial '{trial_id}' has only {len(series)} observations "
                f"(need ≥ 12 for SARIMA). Try a trial with more history."
            )
        }

    # Attempt SARIMA fit
    try:
        model = SARIMAX(
            series,
            order=(2, 1, 1),
            seasonal_order=(1, 0, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fit = model.fit(disp=False, maxiter=300)

        forecast_obj = fit.get_forecast(steps=periods_ahead)
        point_forecast = np.maximum(0, forecast_obj.predicted_mean)

        # Sanity check: diverging SARIMA can produce astronomically large values.
        # If any forecast exceeds 10x the historical peak, fall back to MA.
        historical_peak = float(series.max())
        if np.any(point_forecast > historical_peak * 10) or np.any(np.isnan(point_forecast)):
            raise ValueError("SARIMA forecast diverged — values unreasonably large.")

        # conf_int() returns a DataFrame or ndarray depending on statsmodels version
        conf_int = forecast_obj.conf_int()
        if hasattr(conf_int, "iloc"):
            lower = np.maximum(0, conf_int.iloc[:, 0]).round(1).tolist()
            upper = conf_int.iloc[:, 1].round(1).tolist()
        else:
            lower = np.maximum(0, conf_int[:, 0]).round(1).tolist()
            upper = conf_int[:, 1].round(1).tolist()

        return {
            "trial_id": trial_id,
            "region": region or "All Regions (aggregated)",
            "historical_months": len(series),
            "historical_mean_monthly": round(float(series.mean()), 1),
            "historical_peak_monthly": int(series.max()),
            "historical_total_enrolled": int(series.sum()),
            "forecast_periods": periods_ahead,
            "forecast_values": [round(float(v), 1) for v in point_forecast],
            "forecast_total": round(float(point_forecast.sum()), 1),
            "lower_ci_95": lower,
            "upper_ci_95": upper,
            "model": "SARIMAX(2,1,1)(1,0,1,12)",
            "aic": round(fit.aic, 2),
        }

    except Exception as exc:
        logger.warning(
            "SARIMA failed for trial %s: %s — using moving average fallback.",
            trial_id, exc,
        )
        # Naive fallback: mean of last 6 months
        window = min(6, len(series))
        naive = float(series[-window:].mean())
        return {
            "trial_id": trial_id,
            "region": region or "All Regions (aggregated)",
            "historical_months": len(series),
            "historical_mean_monthly": round(float(series.mean()), 1),
            "historical_total_enrolled": int(series.sum()),
            "forecast_periods": periods_ahead,
            "forecast_values": [round(naive, 1)] * periods_ahead,
            "forecast_total": round(naive * periods_ahead, 1),
            "model": "Moving Average (fallback — SARIMA did not converge)",
        }


# ---------------------------------------------------------------------------
# Rx Demand Forecasting — Holt's Linear Trend
# ---------------------------------------------------------------------------

def forecast_rx_demand(
    df: pd.DataFrame,
    drug_name: str,
    periods_ahead: int = 3,
    model=None,
    feature_list: Optional[list] = None,
) -> dict:
    """
    Forecast monthly Rx prescription demand for a specific drug.

    Uses Holt's linear trend (double exponential smoothing), which works
    well for short-horizon Rx forecasts where the recent trend dominates.
    Aggregates across all regions to give a global demand view.

    Args:
        df: Full clinical trial dataset.
        drug_name: Drug to forecast.
        periods_ahead: Months to project forward.
        model: Optional pre-trained sklearn model (unused if not provided).
        feature_list: Feature list for the sklearn model.

    Returns:
        Dict with historical stats, forward forecast, and demand outlook.
    """
    drug_df = df[df["drug_name"] == drug_name].copy()

    if drug_df.empty:
        return {"error": f"Drug '{drug_name}' not found in the dataset."}

    # Aggregate monthly Rx across all regions
    monthly = (
        drug_df.groupby(["year", "month"])["monthly_rx_prescriptions"]
        .sum()
        .reset_index()
        .sort_values(["year", "month"])
    )

    if len(monthly) < 4:
        return {"error": f"Insufficient data for '{drug_name}' (need ≥ 4 months)."}

    series = monthly["monthly_rx_prescriptions"].values

    # Holt's linear trend method (double exponential smoothing)
    alpha = 0.30  # level smoothing
    beta = 0.10   # trend smoothing

    level = float(series[0])
    trend = float(series[1] - series[0]) if len(series) > 1 else 0.0

    for obs in series[1:]:
        prev_level = level
        level = alpha * obs + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend

    # Project forward
    forecasts = [max(0.0, level + (i + 1) * trend) for i in range(periods_ahead)]

    # Recent 3m vs. prior 3m growth rate
    if len(series) >= 6:
        recent = series[-3:].mean()
        prior = series[-6:-3].mean()
        growth_pct = ((recent / prior) - 1) * 100 if prior > 0 else 0.0
    elif len(series) >= 3:
        recent = series[-3:].mean()
        prior = series[0]
        growth_pct = ((recent / prior) - 1) * 100 if prior > 0 else 0.0
    else:
        growth_pct = 0.0

    outlook = (
        "strong growth" if growth_pct > 15
        else "moderate growth" if growth_pct > 5
        else "stable" if growth_pct > -5
        else "declining"
    )

    phase = drug_df["trial_phase"].value_counts().index[0]
    ta = drug_df["therapeutic_area"].iloc[0]

    return {
        "drug_name": drug_name,
        "therapeutic_area": ta,
        "current_phase": phase,
        "regions_covered": sorted(drug_df["region"].unique().tolist()),
        "historical_months": len(series),
        "avg_monthly_rx": round(float(series.mean()), 1),
        "last_month_rx": round(float(series[-1]), 1),
        "last_3m_avg": round(float(series[-3:].mean()), 1),
        "recent_growth_pct": round(growth_pct, 2),
        "forecast_periods": periods_ahead,
        "forecast_values": [round(v, 1) for v in forecasts],
        "forecast_total": round(sum(forecasts), 1),
        "model": "Holt's Linear Trend (double exponential smoothing)",
        "demand_outlook": outlook,
    }


# ---------------------------------------------------------------------------
# Rx Demand Model — Gradient Boosting (for batch/feature-based forecasting)
# ---------------------------------------------------------------------------

def train_rx_demand_model(df: pd.DataFrame) -> tuple:
    """
    Train a Gradient Boosting model for Rx demand prediction.

    Useful for scenarios where you want to score many (drug, region, month)
    combinations simultaneously, or to understand feature importances
    (e.g., which phase or region contributes most to volume).

    Uses a time-based train/validation split (not random) to avoid leakage.

    Returns:
        Tuple of (fitted model, feature names, validation metrics dict).
    """
    df_feat = engineer_time_features(df)

    # Only train on rows with meaningful Rx volume (exclude Phase I)
    df_feat = df_feat[df_feat["monthly_rx_prescriptions"] > 0].copy()

    if df_feat.empty:
        raise ValueError("No rows with positive Rx prescriptions. Check the dataset.")

    features = [
        "phase_numeric",
        "region_encoded",
        "ta_encoded",
        "months_since_start",
        "trial_maturity",
        "month_sin",
        "month_cos",
        "quarter",
        "patient_enrollment",
        "cumulative_enrollment",
    ]
    features = [f for f in features if f in df_feat.columns]

    # Convert observation_date to datetime for split
    obs_dates = pd.to_datetime(df_feat["observation_date"])
    cutoff = obs_dates.quantile(0.80)

    train_mask = obs_dates <= cutoff
    X = df_feat[features].fillna(0)
    y = df_feat["monthly_rx_prescriptions"]

    X_train, X_val = X[train_mask], X[~train_mask]
    y_train, y_val = y[train_mask], y[~train_mask]

    model = GradientBoostingRegressor(
        n_estimators=400,
        learning_rate=0.04,
        max_depth=5,
        subsample=0.80,
        min_samples_leaf=25,
        random_state=42,
        validation_fraction=0.10,
        n_iter_no_change=25,
        tol=1e-4,
    )
    model.fit(X_train, y_train)

    val_preds = model.predict(X_val).clip(0)
    mae = mean_absolute_error(y_val, val_preds)
    mape = mean_absolute_percentage_error(y_val + 1, val_preds + 1) * 100

    metrics = {
        "val_mae": round(mae, 2),
        "val_mape_pct": round(mape, 2),
        "n_train_rows": int(train_mask.sum()),
        "n_val_rows": int((~train_mask).sum()),
        "n_estimators_used": model.n_estimators_,
    }

    logger.info(
        "GBM Rx model trained — Val MAE: %.1f | Val MAPE: %.1f%%", mae, mape
    )

    # Log top 5 feature importances for interpretability
    importances = sorted(
        zip(features, model.feature_importances_),
        key=lambda x: x[1], reverse=True
    )
    logger.info("Top features: %s", importances[:5])

    return model, features, metrics


# ---------------------------------------------------------------------------
# Growth Analysis
# ---------------------------------------------------------------------------

def get_top_growth_drugs(
    df: pd.DataFrame,
    top_n: int = 10,
    metric: str = "rx",
    min_months: int = 6,
) -> list:
    """
    Rank drugs by recent growth in Rx prescriptions or patient enrollment.

    Computes the percentage change between the most recent 3-month average
    and the prior 3-month average. Only includes drugs with sufficient
    history (min_months) to avoid noise from short-lived trials.

    Args:
        df: Full dataset.
        top_n: Number of top drugs to return.
        metric: 'rx' for prescriptions, 'enrollment' for patient count.
        min_months: Minimum monthly history required.

    Returns:
        List of dicts sorted by growth rate, highest first.
    """
    value_col = (
        "monthly_rx_prescriptions" if metric == "rx" else "patient_enrollment"
    )

    # Exclude Phase I for Rx metric — drugs aren't prescribed pre-approval
    df_filtered = df.copy()
    if metric == "rx":
        df_filtered = df_filtered[df_filtered["trial_phase"] != "Phase I"]

    # Aggregate by drug across all trials and regions
    agg = (
        df_filtered.groupby(["drug_name", "therapeutic_area", "trial_phase", "year", "month"])
        [value_col]
        .sum()
        .reset_index()
        .sort_values(["drug_name", "trial_phase", "year", "month"])
    )

    results = []

    for (drug, ta, phase), group in agg.groupby(
        ["drug_name", "therapeutic_area", "trial_phase"]
    ):
        series = group[value_col].values

        if len(series) < min_months:
            continue

        recent = series[-3:].mean()
        prior = series[-6:-3].mean() if len(series) >= 6 else series[:3].mean()

        # Require a minimum prior volume to avoid noise-driven growth spikes
        min_threshold = 50.0 if metric == "rx" else 5.0
        if prior < min_threshold:
            continue

        growth_pct = ((recent / prior) - 1) * 100

        results.append(
            {
                "drug_name": drug,
                "therapeutic_area": ta,
                "trial_phase": phase,
                "growth_rate_pct": round(growth_pct, 2),
                "recent_3m_avg": round(float(recent), 1),
                "prior_3m_avg": round(float(prior), 1),
                "history_months": len(series),
                "metric": metric,
                "outlook": (
                    "strong growth" if growth_pct > 20
                    else "moderate growth" if growth_pct > 8
                    else "stable" if growth_pct > -5
                    else "declining"
                ),
            }
        )

    # Sort by growth rate, then deduplicate by drug name (keep best phase)
    results.sort(key=lambda x: x["growth_rate_pct"], reverse=True)

    seen_drugs = set()
    unique_results = []
    for r in results:
        if r["drug_name"] not in seen_drugs:
            seen_drugs.add(r["drug_name"])
            unique_results.append(r)

    return unique_results[:top_n]


# ---------------------------------------------------------------------------
# Trial Summary
# ---------------------------------------------------------------------------

def summarize_trial(df: pd.DataFrame, trial_id: str) -> dict:
    """
    Return a comprehensive summary of a specific clinical trial.

    Includes enrollment totals and peaks, Rx volumes, treatment counts,
    and regional coverage. Intended as context for the LLM agent before
    it generates a more detailed forecast or narrative.
    """
    trial_df = df[df["clinical_trial_id"] == trial_id]

    if trial_df.empty:
        return {"error": f"Trial '{trial_id}' not found."}

    # Enrollment trend: compare recent 3 months to prior 3 months
    enroll_series = (
        trial_df.groupby("months_since_start")["patient_enrollment"]
        .sum()
        .sort_index()
        .values
    )
    if len(enroll_series) >= 6:
        recent_enroll = enroll_series[-3:].mean()
        prior_enroll = enroll_series[-6:-3].mean()
        enroll_trend_pct = (
            ((recent_enroll / prior_enroll) - 1) * 100 if prior_enroll > 0 else 0.0
        )
    else:
        enroll_trend_pct = 0.0

    return {
        "trial_id": trial_id,
        "drug_name": trial_df["drug_name"].iloc[0],
        "therapeutic_area": trial_df["therapeutic_area"].iloc[0],
        "trial_phase": trial_df["trial_phase"].iloc[0],
        "trial_start_date": str(trial_df["trial_start_date"].iloc[0]),
        "months_of_data": int(trial_df["months_since_start"].max() + 1),
        "regions": sorted(trial_df["region"].unique().tolist()),
        "n_regions": trial_df["region"].nunique(),
        "total_enrollment": int(trial_df["patient_enrollment"].sum()),
        "avg_monthly_enrollment": round(trial_df["patient_enrollment"].mean(), 1),
        "peak_monthly_enrollment": int(trial_df["patient_enrollment"].max()),
        "enrollment_trend_pct": round(enroll_trend_pct, 2),
        "total_rx_prescriptions": round(trial_df["monthly_rx_prescriptions"].sum(), 1),
        "avg_monthly_rx": round(trial_df["monthly_rx_prescriptions"].mean(), 1),
        "peak_monthly_rx": round(trial_df["monthly_rx_prescriptions"].max(), 1),
        "total_treatment_tx": int(trial_df["treatment_tx_counts"].sum()),
    }
