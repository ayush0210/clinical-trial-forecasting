# Clinical Trial Forecasting Agent

A pharmaceutical analytics platform that simulates the kind of work done at life sciences consultancies like IQVIA, Veeva, and ZS Associates. Combines synthetic data generation, statistical time series forecasting, and a natural language query interface.

---

## Problem Statement

Pharma companies manage hundreds of concurrent clinical trials across multiple therapeutic areas, phases, and global regions. Key analytical challenges include:

- **Enrollment forecasting** — Will we hit our patient accrual targets on time? How does North America compare to Europe?
- **Rx demand planning** — Which drugs are gaining prescription share fastest? What should we project for next quarter?
- **Portfolio prioritization** — Across 50+ drugs in development, which have the strongest momentum signals?

This project builds a prototype analytics platform that answers these questions using statistical forecasting paired with a conversational query interface.

---

## Architecture

```
clinical-trial-forecasting/
├── data_pipeline.py       # Synthetic dataset generation (100k+ rows)
├── forecasting_model.py   # SARIMA enrollment + Holt's Rx demand models
├── agent.py               # Conversational analytics agent with tool use
├── main.py                # CLI entry point and orchestration
├── requirements.txt
└── data/                  # Auto-created on first run
    ├── clinical_trials.csv
    └── clinical_trials.parquet
```

---

## Dataset

### Schema

| Column | Type | Description |
|---|---|---|
| `clinical_trial_id` | string | Unique trial identifier (e.g., `CT-2020-0042`) |
| `drug_name` | string | Drug name using realistic pharma conventions |
| `therapeutic_area` | string | Oncology, CNS, Cardiovascular, Immunology, Metabolic, Rare Disease, Infectious Disease |
| `trial_phase` | string | Phase I, II, III, or IV |
| `region` | string | North America, Europe, Asia Pacific, Latin America, Middle East Africa |
| `trial_start_date` | date | Trial initiation date |
| `observation_date` | date | Month of this data point |
| `months_since_start` | int | Months elapsed since trial start |
| `patient_enrollment` | int | New patients enrolled this month |
| `cumulative_enrollment` | int | Total enrolled since trial start |
| `monthly_rx_prescriptions` | float | Total Rx prescriptions written for this drug/region/month |
| `treatment_tx_counts` | int | Number of treatments administered |
| `drug_growth_rate` | float | Drug-level growth rate parameter |
| `is_blockbuster` | bool | Whether the drug has blockbuster-tier growth |

### Scale

- **~100,000+ rows** across 50+ drugs, 4 trial phases, 5 global regions
- Date range: 2016–2024
- ~650+ unique clinical trials depending on run configuration

### Realistic Dynamics

- **Enrollment curves**: Logistic ramp-up as sites activate → plateau → wind-down as accrual targets are met
- **Rx seasonality**: Q1 dips (insurance resets), Q4 peaks (year-end utilization)
- **Market penetration**: Logistic growth toward a carrying capacity, with 15% of drugs modeled as blockbusters
- **Regional scaling**: North America = 1.0x reference, down to 0.22x for Middle East/Africa

---

## Forecasting Approach

### Enrollment — SARIMA

For each clinical trial, monthly enrollment is modeled as a time series:

```
SARIMAX(2,1,1)(1,0,1,12)
```

- **AR(2)**: Captures momentum in enrollment (active sites persist month-to-month)
- **I(1)**: First differencing for stationarity
- **MA(1)**: Corrects for one-period enrollment shocks (e.g., a site going on hold)
- **Seasonal(1,0,1,12)**: Captures annual seasonality (holiday slowdowns, fiscal year dynamics)

Falls back to a 6-month moving average if the series is too short or SARIMA fails to converge.

### Rx Demand — Holt's Linear Trend

For drug-level Rx forecasting over 1–6 month horizons:

```
Holt's double exponential smoothing
  α (level) = 0.30
  β (trend)  = 0.10
```

Chosen over ARIMA for short-horizon Rx projections because:
1. Recent trend dominates over long-run seasonality at the 3-month horizon
2. Rx series often exhibit structural breaks (launch events, competitor entries) that degrade ARIMA fit
3. Simpler to interpret and explain to commercial stakeholders

### Growth Ranking — Rolling 3m/3m

For competitive landscape analysis, drugs are ranked by the percentage change between their most recent 3-month average and the prior 3-month average:

```
growth_pct = (avg(t-2:t) / avg(t-5:t-3) - 1) × 100
```

This windowed comparison is standard in pharma commercial analytics for identifying breakout drugs before they appear in analyst reports.

---

## Conversational Query Interface

The agent module (`agent.py`) wraps an LLM backend with domain-specific tools, enabling natural language queries over the dataset.

### Tools

| Tool | Purpose |
|---|---|
| `query_dataset` | Filter and aggregate raw data by drug, trial, region, phase, or therapeutic area |
| `forecast_enrollment` | Run SARIMA forecast for a specific trial |
| `forecast_rx_demand` | Run Holt's forecast for a specific drug |
| `get_top_growth_drugs` | Rank drugs by recent Rx or enrollment growth |
| `get_trial_summary` | Pull a comprehensive snapshot of a specific trial |

### Query Loop

```
User query
    → Model selects which tools to call
    → Tools execute against the in-memory DataFrame
    → Results returned as JSON
    → Model synthesizes a narrative response
    → Repeat until stop_reason == "end_turn"
```

The loop is capped at 12 iterations. Tool errors are returned as structured `{"error": "..."}` dicts so the model can surface issues in natural language rather than crashing.

---

## Setup

### Install dependencies

```bash
cd clinical-trial-forecasting
pip install -r requirements.txt
```

### Set API key

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

### Run

```bash
# Run example queries (generates dataset on first run)
python main.py

# Interactive REPL
python main.py --interactive

# Force dataset regeneration
python main.py --regenerate

# Print dataset stats only
python main.py --stats
```

---

## Example Queries & Outputs

```
Query: "Forecast enrollment for CT-2020-0042 over the next 6 months."

Response: Trial CT-2020-0042 is a Phase III study of mavacamten-c (Cardiovascular),
currently enrolling across 4 regions with 847 total patients enrolled to date.
Based on SARIMA(2,1,1)(1,0,1,12) fitted on 48 months of history:

  Month 1: 38.2  (95% CI: 22.1 – 54.3)
  Month 2: 41.7  (95% CI: 24.8 – 58.6)
  Month 3: 36.9  (95% CI: 19.4 – 54.4)
  Month 4: 29.1  (95% CI: 10.2 – 48.0)
  Month 5: 22.4  (95% CI:  2.1 – 42.7)
  Month 6: 18.8  (95% CI:  0.0 – 39.9)

Projected 6-month total: ~187 patients. The declining trend reflects the
wind-down phase typical of Phase III trials approaching their accrual target.
Confidence intervals widen significantly beyond month 3 — treat months
4–6 as directional guidance rather than a firm projection.
```

```
Query: "Which drugs are seeing the highest Rx growth right now?"

Response: Based on 3m/3m rolling growth analysis across the full portfolio:

  1. tirzepatide-r (Metabolic, Phase IV) — +47.3% growth
     Recent 3m avg: 28,400 Rx | Prior 3m avg: 19,280 Rx

  2. donanemab-c (CNS, Phase III) — +38.1% growth
     Recent 3m avg: 12,100 Rx | Prior 3m avg: 8,760 Rx

  3. bimekizumab-p (Immunology, Phase III) — +31.4% growth
  ...
```

```
Query: "What's the regional enrollment split for the Oncology therapeutic area?"

Response: Across all active Oncology trials, North America leads with 42% of
total enrollment (814,200 patients), followed by Europe at 31% (600,100)
and Asia Pacific at 18% (349,400). Latin America and Middle East/Africa
account for the remaining 9%, consistent with typical Phase II-III Oncology
trial design where US/EU sites drive enrollment and APAC sites supplement.
```

---

## Design Notes

- **Parquet over CSV** for the main dataset (4–8x smaller, 10x faster load)
- **Stateless forecasting functions** — pure functions that take a DataFrame; no global model state
- **Tool errors as data** — rather than raising exceptions, tools return `{"error": "..."}` so the model can surface issues naturally in conversation
- **SARIMA fallback** — short series or non-convergence gracefully falls back to moving average with a note in the response
- **Conversation history** persists across turns in interactive mode; `reset_conversation()` clears it for a fresh session
