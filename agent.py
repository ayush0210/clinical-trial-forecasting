"""
Clinical Trial Forecasting Agent — Conversational Analytics Interface

Provides a natural language interface over clinical trial and pharmaceutical
market data by combining an LLM backend with domain-specific analysis tools.

Architecture:
  - Tool definitions expose forecasting functions to the model
  - Agentic loop handles multi-step tool use and response synthesis
  - Conversation history enables multi-turn analysis sessions
"""

import json
import logging
from typing import Any, Optional

import anthropic
import pandas as pd

from forecasting_model import (
    forecast_enrollment,
    forecast_rx_demand,
    get_top_growth_drugs,
    summarize_trial,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a senior pharmaceutical data scientist at a global life sciences analytics consultancy.

You have access to a large clinical trial dataset covering dozens of drugs across oncology, CNS, cardiovascular, immunology, metabolic, rare disease, and infectious disease therapeutic areas. The data spans multiple trial phases and global regions.

Your role is to answer analytical questions with precision and commercial awareness. You should:
- Always use the available tools to retrieve data before making any quantitative claims
- Cite specific numbers from tool outputs — never estimate or make up figures
- Contextualize forecasts with appropriate uncertainty language ("based on current trends...", "assuming stable enrollment...")
- Flag data limitations honestly (e.g., "this trial has limited history, so confidence intervals are wide")
- Compare drugs and trials in context (e.g., "this is above the therapeutic area average of X")
- Highlight commercially relevant insights (growth inflection points, regional disparities, competitive dynamics)

Speak as a domain expert, not a data retrieval system. After getting tool results, synthesize them into a clear, narrative answer."""

# ---------------------------------------------------------------------------
# Tool Definitions
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS = [
    {
        "name": "query_dataset",
        "description": (
            "Query summary statistics from the clinical trial dataset. Supports filtering "
            "by drug, trial ID, region, phase, or therapeutic area. Returns enrollment "
            "volumes, Rx prescriptions, treatment counts, and regional breakdowns."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filter_type": {
                    "type": "string",
                    "enum": ["drug", "trial", "region", "phase", "therapeutic_area", "all"],
                    "description": "Dimension to filter the dataset on.",
                },
                "filter_value": {
                    "type": "string",
                    "description": (
                        "Value to filter on. For filter_type='all', use 'all'. "
                        "Examples: 'vemuratinib', 'CT-2019-0001', 'Europe', 'Phase III', 'Oncology'."
                    ),
                },
                "aggregation": {
                    "type": "string",
                    "enum": ["summary", "monthly_trend", "regional_breakdown"],
                    "description": (
                        "summary: high-level stats | "
                        "monthly_trend: last 12 months time series | "
                        "regional_breakdown: per-region comparison."
                    ),
                },
            },
            "required": ["filter_type", "filter_value", "aggregation"],
        },
    },
    {
        "name": "forecast_enrollment",
        "description": (
            "Forecast future patient enrollment for a specific clinical trial using "
            "SARIMA time series modeling. Captures seasonal patterns and autoregressive "
            "dynamics in enrollment. Returns point forecast and 95% confidence intervals."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "trial_id": {
                    "type": "string",
                    "description": "Clinical trial ID, e.g. 'CT-2020-0042'.",
                },
                "region": {
                    "type": "string",
                    "description": (
                        "Optional: restrict to a specific region such as 'North America' "
                        "or 'Europe'. If omitted, aggregates all regions."
                    ),
                },
                "periods_ahead": {
                    "type": "integer",
                    "description": "Number of months to forecast. Default 6, max 24.",
                    "default": 6,
                },
            },
            "required": ["trial_id"],
        },
    },
    {
        "name": "forecast_rx_demand",
        "description": (
            "Forecast monthly Rx prescription demand for a drug using Holt's linear "
            "trend method. Aggregates across all regions. Best for 1–6 month horizons. "
            "Returns trend direction, growth rate, and forward-looking demand estimate."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "drug_name": {
                    "type": "string",
                    "description": "Name of the drug (must match dataset exactly).",
                },
                "periods_ahead": {
                    "type": "integer",
                    "description": "Months to forecast forward. Default 3.",
                    "default": 3,
                },
            },
            "required": ["drug_name"],
        },
    },
    {
        "name": "get_top_growth_drugs",
        "description": (
            "Identify the drugs with the highest recent growth in Rx prescriptions "
            "or patient enrollment. Compares the most recent 3-month average to the "
            "prior 3-month period. Useful for competitive landscape analysis and "
            "identifying breakout drugs."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "top_n": {
                    "type": "integer",
                    "description": "Number of top drugs to return. Default 10.",
                    "default": 10,
                },
                "metric": {
                    "type": "string",
                    "enum": ["rx", "enrollment"],
                    "description": "Rank by 'rx' (prescriptions) or 'enrollment'. Default 'rx'.",
                    "default": "rx",
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_trial_summary",
        "description": (
            "Retrieve a comprehensive snapshot of a clinical trial including enrollment "
            "totals and trajectory, Rx volumes, treatment counts, regional coverage, "
            "and recent trend direction. Use this to get context before running a forecast."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "trial_id": {
                    "type": "string",
                    "description": "Clinical trial ID to summarize.",
                },
            },
            "required": ["trial_id"],
        },
    },
]


# ---------------------------------------------------------------------------
# Agent Class
# ---------------------------------------------------------------------------

class ClinicalTrialAgent:
    """
    Conversational analytics agent for pharmaceutical data.

    Maintains conversation history for multi-turn sessions. Each call to
    chat() runs the full agentic loop: send query → handle tool calls →
    return synthesized response.

    Usage:
        agent = ClinicalTrialAgent(df)
        response = agent.chat("Forecast enrollment for CT-2021-0015")
        response = agent.chat("What's the outlook vs. last quarter?")  # remembers context
        agent.reset_conversation()  # start fresh
    """

    def __init__(self, df: pd.DataFrame, model: str = "claude-opus-4-6"):
        self.client = anthropic.Anthropic()
        self.df = df
        self.model = model
        self.conversation_history: list[dict] = []

        logger.info(
            "Agent initialized — %d rows, %d drugs, model=%s",
            len(df),
            df["drug_name"].nunique(),
            model,
        )

    # ------------------------------------------------------------------
    # Tool Execution
    # ------------------------------------------------------------------

    def _execute_tool(self, tool_name: str, tool_input: dict) -> Any:
        """
        Dispatch a tool call to the appropriate forecasting function.

        Wraps each function call so errors are returned as structured
        dicts rather than exceptions — the LLM can then acknowledge
        the error and adapt its approach.
        """
        try:
            if tool_name == "query_dataset":
                return self._query_dataset(
                    filter_type=tool_input["filter_type"],
                    filter_value=tool_input["filter_value"],
                    aggregation=tool_input["aggregation"],
                )

            elif tool_name == "forecast_enrollment":
                return forecast_enrollment(
                    df=self.df,
                    trial_id=tool_input["trial_id"],
                    region=tool_input.get("region"),
                    periods_ahead=tool_input.get("periods_ahead", 6),
                )

            elif tool_name == "forecast_rx_demand":
                return forecast_rx_demand(
                    df=self.df,
                    drug_name=tool_input["drug_name"],
                    periods_ahead=tool_input.get("periods_ahead", 3),
                )

            elif tool_name == "get_top_growth_drugs":
                return get_top_growth_drugs(
                    df=self.df,
                    top_n=tool_input.get("top_n", 10),
                    metric=tool_input.get("metric", "rx"),
                )

            elif tool_name == "get_trial_summary":
                return summarize_trial(
                    df=self.df,
                    trial_id=tool_input["trial_id"],
                )

            else:
                return {"error": f"Unknown tool: '{tool_name}'"}

        except Exception as exc:
            logger.error("Tool '%s' raised an exception: %s", tool_name, exc)
            return {"error": f"Tool execution failed: {exc}"}

    def _query_dataset(
        self,
        filter_type: str,
        filter_value: str,
        aggregation: str,
    ) -> dict:
        """
        Apply a filter + aggregation to the dataset and return summary stats.

        Called internally by _execute_tool — not exposed directly to callers.
        """
        df = self.df.copy()

        # Apply the requested filter
        filter_map = {
            "drug": ("drug_name", lambda col, val: col.str.lower() == val.lower()),
            "trial": ("clinical_trial_id", lambda col, val: col == val),
            "region": ("region", lambda col, val: col.str.lower() == val.lower()),
            "phase": ("trial_phase", lambda col, val: col.str.lower() == val.lower()),
            "therapeutic_area": (
                "therapeutic_area",
                lambda col, val: col.str.lower() == val.lower(),
            ),
        }

        if filter_type in filter_map and filter_value.lower() != "all":
            col_name, comparator = filter_map[filter_type]
            df = df[comparator(df[col_name], filter_value)]

        if df.empty:
            return {
                "error": f"No data found for {filter_type}='{filter_value}'. "
                         f"Check the value and try again."
            }

        # Aggregation logic
        if aggregation == "summary":
            return {
                "total_rows": len(df),
                "unique_drugs": int(df["drug_name"].nunique()),
                "unique_trials": int(df["clinical_trial_id"].nunique()),
                "unique_regions": int(df["region"].nunique()),
                "date_range": {
                    "start": str(pd.to_datetime(df["observation_date"]).min().date()),
                    "end": str(pd.to_datetime(df["observation_date"]).max().date()),
                },
                "total_enrollment": int(df["patient_enrollment"].sum()),
                "avg_monthly_enrollment": round(df["patient_enrollment"].mean(), 1),
                "peak_monthly_enrollment": int(df["patient_enrollment"].max()),
                "total_rx_prescriptions": round(df["monthly_rx_prescriptions"].sum(), 1),
                "avg_monthly_rx": round(df["monthly_rx_prescriptions"].mean(), 1),
                "total_treatment_tx": int(df["treatment_tx_counts"].sum()),
                "phases_present": df["trial_phase"].value_counts().to_dict(),
                "therapeutic_areas": df["therapeutic_area"].value_counts().to_dict(),
                "top_5_drugs_by_enrollment": (
                    df.groupby("drug_name")["patient_enrollment"]
                    .sum()
                    .sort_values(ascending=False)
                    .head(5)
                    .astype(int)
                    .to_dict()
                ),
                "top_5_drugs_by_rx": (
                    df.groupby("drug_name")["monthly_rx_prescriptions"]
                    .sum()
                    .sort_values(ascending=False)
                    .head(5)
                    .round(0)
                    .astype(int)
                    .to_dict()
                ),
            }

        elif aggregation == "monthly_trend":
            obs_dates = pd.to_datetime(df["observation_date"])
            trend = (
                df.assign(obs_date=obs_dates)
                .groupby("obs_date")
                .agg(
                    total_enrollment=("patient_enrollment", "sum"),
                    total_rx=("monthly_rx_prescriptions", "sum"),
                    total_tx=("treatment_tx_counts", "sum"),
                    unique_trials=("clinical_trial_id", "nunique"),
                )
                .tail(12)
                .reset_index()
            )
            trend["obs_date"] = trend["obs_date"].astype(str)
            return {"monthly_trend_last_12m": trend.round(1).to_dict(orient="records")}

        elif aggregation == "regional_breakdown":
            breakdown = (
                df.groupby("region")
                .agg(
                    total_enrollment=("patient_enrollment", "sum"),
                    avg_monthly_rx=("monthly_rx_prescriptions", "mean"),
                    total_rx=("monthly_rx_prescriptions", "sum"),
                    unique_trials=("clinical_trial_id", "nunique"),
                    unique_drugs=("drug_name", "nunique"),
                )
                .reset_index()
                .round(1)
            )
            return {"regional_breakdown": breakdown.to_dict(orient="records")}

        return {"error": f"Unknown aggregation type: '{aggregation}'"}

    # ------------------------------------------------------------------
    # Agentic Loop
    # ------------------------------------------------------------------

    def chat(self, user_query: str, verbose: bool = True) -> str:
        """
        Process a natural language query through the agentic tool-use loop.

        Sends the query to the model, which may invoke tools zero or more times
        before generating a final text response. The loop continues until
        stop_reason is 'end_turn' or the iteration cap is hit.

        Args:
            user_query: User's natural language question.
            verbose: If True, logs each tool call as it executes.

        Returns:
            The model's final synthesized response as a string.
        """
        self.conversation_history.append({"role": "user", "content": user_query})
        messages = list(self.conversation_history)

        max_iterations = 12  # safety cap to prevent runaway loops

        for iteration in range(max_iterations):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=TOOL_DEFINITIONS,
                messages=messages,
            )

            # Append the assistant's turn (may include tool_use blocks)
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                # Extract the final text block
                final_text = next(
                    (b.text for b in response.content if b.type == "text"),
                    "No response generated.",
                )
                # Persist the resolved response to conversation history
                self.conversation_history.append(
                    {"role": "assistant", "content": final_text}
                )
                return final_text

            elif response.stop_reason == "tool_use":
                tool_results = []

                for block in response.content:
                    if block.type != "tool_use":
                        continue

                    if verbose:
                        logger.info(
                            "[Tool call] %s — input: %s",
                            block.name,
                            json.dumps(block.input, default=str)[:300],
                        )

                    result = self._execute_tool(block.name, block.input)

                    if verbose:
                        result_preview = json.dumps(result, default=str)[:200]
                        logger.info("[Tool result] %s: %s...", block.name, result_preview)

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps(result, default=str),
                        }
                    )

                messages.append({"role": "user", "content": tool_results})

            else:
                logger.warning(
                    "Unexpected stop_reason '%s' at iteration %d.",
                    response.stop_reason, iteration,
                )
                break

        return "Agent reached maximum iterations without producing a final response."

    # ------------------------------------------------------------------
    # Utility Methods
    # ------------------------------------------------------------------

    def reset_conversation(self) -> None:
        """Clear conversation history to start a fresh session."""
        self.conversation_history = []
        logger.debug("Conversation history cleared.")

    def get_available_trials(self, n: int = 20) -> list:
        """Return a sample of trial IDs from the dataset."""
        return self.df["clinical_trial_id"].drop_duplicates().head(n).tolist()

    def get_available_drugs(self) -> list:
        """Return all drug names present in the dataset, sorted."""
        return sorted(self.df["drug_name"].unique().tolist())

    def get_dataset_stats(self) -> dict:
        """Return high-level stats about the loaded dataset."""
        return {
            "total_rows": len(self.df),
            "unique_trials": self.df["clinical_trial_id"].nunique(),
            "unique_drugs": self.df["drug_name"].nunique(),
            "unique_regions": self.df["region"].nunique(),
            "date_range": {
                "start": str(pd.to_datetime(self.df["observation_date"]).min().date()),
                "end": str(pd.to_datetime(self.df["observation_date"]).max().date()),
            },
            "phases": self.df["trial_phase"].value_counts().to_dict(),
            "therapeutic_areas": self.df["therapeutic_area"].value_counts().to_dict(),
        }
