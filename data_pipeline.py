"""
Clinical Trial Forecasting Agent — Data Pipeline

Generates synthetic pharmaceutical datasets mimicking real-world clinical
trial dynamics. Covers enrollment curves, Rx prescription demand, and
treatment counts across drugs, phases, and global regions.

Dataset target: 100,000+ rows with realistic temporal patterns.
"""

import logging
import os
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Master drug portfolio — realistic pharma naming conventions
# (small molecules end in -nib/-lib, biologics in -mab/-zumab, etc.)
# ---------------------------------------------------------------------------
DRUG_PORTFOLIO = [
    # Oncology
    ("vemuratinib", "Oncology"),
    ("celistatin", "Oncology"),
    ("doramab", "Oncology"),
    ("paxelumab", "Oncology"),
    ("zolcitinib", "Oncology"),
    ("rafenib-c", "Oncology"),
    ("mirvetinib", "Oncology"),
    ("abrocitinib-x", "Oncology"),
    ("poziotinib", "Oncology"),
    ("adagrasib-p", "Oncology"),
    ("sotorasib-c", "Oncology"),
    ("capivasertib", "Oncology"),
    # CNS
    ("sertomazine", "CNS"),
    ("brexanolol-c", "CNS"),
    ("zuranolone-x", "CNS"),
    ("tanezumab-r", "CNS"),
    ("pridopidine-c", "CNS"),
    ("ataluren-r", "CNS"),
    ("lecanemab-x", "CNS"),
    ("donanemab-c", "CNS"),
    # Cardiovascular
    ("inclisiran-p", "Cardiovascular"),
    ("bempedoic-r", "Cardiovascular"),
    ("mavacamten-c", "Cardiovascular"),
    ("obicetrapib-x", "Cardiovascular"),
    ("abelacimab", "Cardiovascular"),
    ("milvexian-c", "Cardiovascular"),
    ("ziltivekimab", "Cardiovascular"),
    ("pelacarsen-r", "Cardiovascular"),
    # Immunology
    ("guselkumab-x", "Immunology"),
    ("risankizumab-c", "Immunology"),
    ("bimekizumab-p", "Immunology"),
    ("spesolimab-r", "Immunology"),
    ("ianalumab-x", "Immunology"),
    ("itepekimab-r", "Immunology"),
    ("astegolimab-c", "Immunology"),
    ("tezepelumab-x", "Immunology"),
    # Metabolic / Diabetes
    ("tirzepatide-r", "Metabolic"),
    ("efpeglenatide-x", "Metabolic"),
    ("cagrilintide-p", "Metabolic"),
    ("retatrutide-x", "Metabolic"),
    ("orforglipron-c", "Metabolic"),
    ("danuglipron-r", "Metabolic"),
    # Rare Disease
    ("lumasiran-c", "Rare Disease"),
    ("givosiran-r", "Rare Disease"),
    ("casimersen-p", "Rare Disease"),
    ("viltolarsen-c", "Rare Disease"),
    ("nedosiran-r", "Rare Disease"),
    ("fitusiran-c", "Rare Disease"),
    # Infectious Disease
    ("nirmatrelvir-x", "Infectious Disease"),
    ("ensitrelvir-c", "Infectious Disease"),
    ("obeldesivir-r", "Infectious Disease"),
]

REGIONS = [
    "North America",
    "Europe",
    "Asia Pacific",
    "Latin America",
    "Middle East Africa",
]

TRIAL_PHASES = ["Phase I", "Phase II", "Phase III", "Phase IV"]

# Enrollment and Rx parameters by trial phase
# Peak enrollment reflects realistic site capacity per region
PHASE_PARAMS = {
    "Phase I": {
        "duration_range": (12, 30),
        "peak_enrollment": (5, 60),
        "ramp_months": 3,
        "rx_base_scale": 0.0,  # typically not yet approved
    },
    "Phase II": {
        "duration_range": (24, 48),
        "peak_enrollment": (60, 350),
        "ramp_months": 6,
        "rx_base_scale": 0.05,
    },
    "Phase III": {
        "duration_range": (36, 72),
        "peak_enrollment": (200, 1800),
        "ramp_months": 9,
        "rx_base_scale": 0.30,
    },
    "Phase IV": {
        "duration_range": (48, 120),
        "peak_enrollment": (400, 4500),
        "ramp_months": 12,
        "rx_base_scale": 1.0,
    },
}

# Regions contribute proportionally to US market size
REGION_SCALE = {
    "North America": 1.00,
    "Europe": 0.82,
    "Asia Pacific": 0.65,
    "Latin America": 0.38,
    "Middle East Africa": 0.22,
}


def _sigmoid(t: np.ndarray, midpoint: float, steepness: float = 0.55) -> np.ndarray:
    """Smooth S-curve used to model enrollment ramp-up."""
    return 1.0 / (1.0 + np.exp(-steepness * (t - midpoint)))


def generate_enrollment_curve(
    duration_months: int,
    peak_monthly: int,
    ramp_months: int,
    phase: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Simulate realistic patient enrollment trajectory over a trial's lifetime.

    Clinical trials ramp up slowly as sites get activated, plateau when
    all sites are enrolling, then wind down as targets are met. This shape
    is approximated with a logistic ramp and optional late-stage decline.
    """
    t = np.arange(duration_months, dtype=float)

    # Logistic enrollment ramp: slow start, then rapid acceleration
    ramp = _sigmoid(t, midpoint=ramp_months, steepness=0.6)

    # Late-stage wind-down (Phase III/IV trials often stop new enrollment
    # before the protocol ends as they hit their accrual targets)
    wind_down = np.ones(duration_months)
    if phase in ("Phase III", "Phase IV"):
        wind_start = int(duration_months * 0.72)
        if wind_start < duration_months:
            wind_down[wind_start:] = np.linspace(1.0, 0.25, duration_months - wind_start)

    base_curve = ramp * wind_down * peak_monthly

    # Overdispersed noise — real enrollment is lumpy (batch site activations)
    noise_sigma = 0.14 * base_curve + 1.5
    noise = rng.normal(0, noise_sigma)

    enrollment = np.maximum(0, base_curve + noise).round().astype(int)
    return enrollment


def generate_rx_series(
    duration_months: int,
    base_monthly_rx: float,
    growth_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate monthly Rx prescription demand with logistic market penetration.

    Models the typical drug lifecycle: slow initial uptake as prescribers
    gain experience, then acceleration as evidence builds, then saturation
    as market matures and competition enters.
    """
    t = np.arange(duration_months, dtype=float)

    # Logistic growth toward a carrying capacity
    carrying_capacity = base_monthly_rx * (1 + growth_rate * 18)
    r = growth_rate * 0.12
    midpoint = duration_months * 0.38

    trend = carrying_capacity / (1.0 + np.exp(-r * (t - midpoint)))

    # Seasonal pattern: Q1 dips, Q4 peaks (insurance resets, flu season dynamics)
    month_index = t.astype(int) % 12
    seasonal_factors = np.array(
        [0.91, 0.87, 0.95, 1.03, 1.06, 1.02, 0.97, 0.96, 1.01, 1.07, 1.09, 1.05]
    )
    seasonality = seasonal_factors[month_index]
    trend = trend * seasonality

    # Add noise proportional to volume
    noise = rng.normal(0, trend * 0.07 + 8)
    rx_series = np.maximum(0, trend + noise)

    return rx_series.round(1)


def _generate_trial_records(
    drug_name: str,
    therapeutic_area: str,
    phase: str,
    trial_id: str,
    trial_start: datetime,
    drug_growth_rate: float,
    is_blockbuster: bool,
    rng: np.random.Generator,
) -> list:
    """
    Generate all monthly records for a single (trial, set-of-regions) run.

    Extracted to allow build_dataset to call it in multiple passes when
    hitting the row target requires more records than a single pass produces.
    """
    params = PHASE_PARAMS[phase]
    duration = int(rng.integers(*params["duration_range"]))

    n_regions = int(rng.integers(2, len(REGIONS) + 1))
    trial_regions = rng.choice(REGIONS, size=n_regions, replace=False)

    records = []

    for region in trial_regions:
        region_scale = REGION_SCALE[region]

        peak_low, peak_high = params["peak_enrollment"]
        peak_enrollment = max(2, int(rng.integers(peak_low, peak_high) * region_scale))

        enrollment = generate_enrollment_curve(
            duration_months=duration,
            peak_monthly=peak_enrollment,
            ramp_months=params["ramp_months"],
            phase=phase,
            rng=rng,
        )

        base_rx = rng.uniform(400, 12000) * region_scale * params["rx_base_scale"]
        if is_blockbuster and phase in ("Phase III", "Phase IV"):
            base_rx *= rng.uniform(3.0, 9.0)

        rx_series = generate_rx_series(
            duration_months=duration,
            base_monthly_rx=base_rx,
            growth_rate=drug_growth_rate,
            rng=rng,
        )

        tx_multiplier = rng.uniform(1.4, 3.8)
        tx_series = (
            enrollment * tx_multiplier
            + rx_series * 0.07
            + rng.normal(0, 4, duration)
        ).clip(0).round().astype(int)

        cumulative_enrollment = 0
        for month_idx in range(duration):
            obs_date = trial_start + timedelta(days=30 * month_idx)

            if obs_date > datetime(2024, 12, 31):
                break

            monthly_enrollment = int(enrollment[month_idx])
            cumulative_enrollment += monthly_enrollment

            records.append(
                {
                    "clinical_trial_id": trial_id,
                    "drug_name": drug_name,
                    "therapeutic_area": therapeutic_area,
                    "trial_phase": phase,
                    "region": region,
                    "trial_start_date": trial_start.strftime("%Y-%m-%d"),
                    "observation_date": obs_date.strftime("%Y-%m-%d"),
                    "year": obs_date.year,
                    "month": obs_date.month,
                    "months_since_start": month_idx,
                    "patient_enrollment": monthly_enrollment,
                    "cumulative_enrollment": cumulative_enrollment,
                    "monthly_rx_prescriptions": float(rx_series[month_idx]),
                    "treatment_tx_counts": int(tx_series[month_idx]),
                    "is_blockbuster": bool(is_blockbuster),
                    "drug_growth_rate": round(float(drug_growth_rate), 4),
                }
            )

    return records


def build_dataset(n_target_rows: int = 100_000, random_seed: int = 42) -> pd.DataFrame:
    """
    Build the full synthetic pharmaceutical dataset.

    One row = one monthly observation for a (trial, region) pair.
    Iterates through the drug portfolio in multiple passes until the
    target row count is reached. This ensures reproducible scale
    regardless of duration distributions and date cutoffs.

    Args:
        n_target_rows: Minimum number of rows to generate.
        random_seed: Seed for full reproducibility.

    Returns:
        DataFrame with enrollment, Rx, and treatment count time series.
    """
    rng = np.random.default_rng(random_seed)
    all_records = []
    trial_counter = 1

    logger.info(
        "Building dataset: target=%d rows, %d base drugs", n_target_rows, len(DRUG_PORTFOLIO)
    )

    # Keep generating passes over the portfolio until we hit the target
    # Each pass produces a new set of trial IDs with fresh random parameters
    while len(all_records) < n_target_rows:
        for drug_name, therapeutic_area in DRUG_PORTFOLIO:
            if len(all_records) >= n_target_rows:
                break

            # Drug-level properties — consistent across all phases for this drug
            drug_growth_rate = rng.uniform(0.03, 0.22)
            is_blockbuster = rng.random() < 0.15
            if is_blockbuster:
                drug_growth_rate = rng.uniform(0.20, 0.55)

            # Each drug participates in 2–4 consecutive phases
            n_phases = int(rng.integers(2, 5))
            phase_indices = sorted(
                rng.choice(len(TRIAL_PHASES), size=min(n_phases, 4), replace=False).tolist()
            )
            active_phases = [TRIAL_PHASES[i] for i in phase_indices]

            for phase in active_phases:
                trial_id = f"CT-{2015 + (trial_counter % 9):04d}-{trial_counter:04d}"
                trial_counter += 1

                # Start dates staggered: earlier starts → more observed months
                start_year = int(rng.integers(2016, 2022))
                start_month = int(rng.integers(1, 13))
                trial_start = datetime(start_year, start_month, 1)

                records = _generate_trial_records(
                    drug_name=drug_name,
                    therapeutic_area=therapeutic_area,
                    phase=phase,
                    trial_id=trial_id,
                    trial_start=trial_start,
                    drug_growth_rate=drug_growth_rate,
                    is_blockbuster=is_blockbuster,
                    rng=rng,
                )
                all_records.extend(records)

    df = pd.DataFrame(all_records)

    logger.info(
        "Dataset built: %d rows | %d unique trials | %d drugs | %d regions",
        len(df),
        df["clinical_trial_id"].nunique(),
        df["drug_name"].nunique(),
        df["region"].nunique(),
    )

    return df


def save_dataset(df: pd.DataFrame, output_dir: str = "data") -> dict:
    """
    Persist dataset to both CSV and Parquet.

    Parquet is the preferred format for large datasets — 4–8x smaller
    and significantly faster to load. CSV is kept for portability.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    csv_path = os.path.join(output_dir, "clinical_trials.csv")
    parquet_path = os.path.join(output_dir, "clinical_trials.parquet")

    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False, compression="snappy")

    sizes = {
        "csv_mb": round(os.path.getsize(csv_path) / 1e6, 1),
        "parquet_mb": round(os.path.getsize(parquet_path) / 1e6, 1),
    }
    logger.info(
        "Saved dataset — CSV: %sMB at %s | Parquet: %sMB at %s",
        sizes["csv_mb"], csv_path,
        sizes["parquet_mb"], parquet_path,
    )

    return {"csv": csv_path, "parquet": parquet_path}


def load_dataset(data_dir: str = "data") -> pd.DataFrame:
    """
    Load the dataset from disk. Prefers Parquet over CSV for speed.

    Raises FileNotFoundError if neither format is present — caller should
    run build_dataset() and save_dataset() first.
    """
    parquet_path = os.path.join(data_dir, "clinical_trials.parquet")
    csv_path = os.path.join(data_dir, "clinical_trials.csv")

    if os.path.exists(parquet_path):
        logger.info("Loading from Parquet: %s", parquet_path)
        df = pd.read_parquet(parquet_path)
    elif os.path.exists(csv_path):
        logger.info("Loading from CSV: %s", csv_path)
        df = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(
            f"No dataset found in '{data_dir}'. Run build_dataset() first."
        )

    # Coerce date columns to datetime
    for col in ("trial_start_date", "observation_date"):
        if col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = pd.to_datetime(df[col])

    return df
