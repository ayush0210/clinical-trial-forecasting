"""
Clinical Trial Forecasting Agent — Entry Point

Usage:
  python main.py                   Run example queries (default)
  python main.py --interactive     Interactive REPL session
  python main.py --regenerate      Rebuild the synthetic dataset from scratch
  python main.py --stats           Print dataset stats and exit
"""

import argparse
import logging
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

from agent import ClinicalTrialAgent
from data_pipeline import build_dataset, load_dataset, save_dataset

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

DATA_DIR = "data"


# ---------------------------------------------------------------------------
# Dataset management
# ---------------------------------------------------------------------------

def ensure_dataset(data_dir: str = DATA_DIR) -> pd.DataFrame:
    """
    Load the dataset from disk, or generate it fresh if missing.

    Generation takes ~15–30 seconds for 100k+ rows. Subsequent runs
    load from Parquet in under 1 second.
    """
    parquet_path = os.path.join(data_dir, "clinical_trials.parquet")

    if os.path.exists(parquet_path):
        logger.info("Loading existing dataset from %s", parquet_path)
        df = load_dataset(data_dir)
        logger.info("Loaded %d rows.", len(df))
        return df

    logger.info("No dataset found — generating synthetic data (~100k rows)...")
    t0 = time.time()
    df = build_dataset(n_target_rows=100_000)
    elapsed = time.time() - t0
    logger.info("Generated %d rows in %.1f seconds.", len(df), elapsed)

    paths = save_dataset(df, data_dir)
    logger.info(
        "Saved to disk — CSV: %s | Parquet: %s",
        paths["csv"], paths["parquet"],
    )

    return df


def print_dataset_stats(df: pd.DataFrame) -> None:
    """Print a formatted overview of the dataset to stdout."""
    print("\n" + "=" * 65)
    print("DATASET OVERVIEW")
    print("=" * 65)
    print(f"  Total rows          : {len(df):,}")
    print(f"  Unique trials       : {df['clinical_trial_id'].nunique():,}")
    print(f"  Unique drugs        : {df['drug_name'].nunique():,}")
    print(f"  Regions             : {', '.join(sorted(df['region'].unique()))}")
    print(f"  Date range          : {df['observation_date'].min()} → {df['observation_date'].max()}")

    print("\n  Phase distribution:")
    for phase, count in df["trial_phase"].value_counts().items():
        print(f"    {phase:<12} {count:>8,} rows")

    print("\n  Therapeutic areas:")
    for ta, count in df["therapeutic_area"].value_counts().items():
        print(f"    {ta:<25} {count:>7,} rows")

    print("\n  Sample trial IDs:")
    for tid in df["clinical_trial_id"].drop_duplicates().head(8).tolist():
        print(f"    {tid}")

    print("\n  Sample drug names:")
    for drug in sorted(df["drug_name"].unique())[:10]:
        print(f"    {drug}")

    print("=" * 65 + "\n")


# ---------------------------------------------------------------------------
# Demo queries
# ---------------------------------------------------------------------------

def run_example_queries(agent: ClinicalTrialAgent) -> None:
    """
    Run a set of representative queries to showcase the agent's capabilities.

    Uses real trial IDs and drug names from the dataset so outputs are
    always grounded in actual data.
    """
    sample_trials = agent.get_available_trials(n=10)
    sample_drugs = agent.get_available_drugs()

    queries = [
        # Trial summary + enrollment forecast
        f"Give me a full summary of trial {sample_trials[0]} — "
        f"enrollment totals, regional coverage, and Rx volume.",

        f"Forecast patient enrollment for trial {sample_trials[2]} "
        f"over the next 6 months. Highlight any risks to the projection.",

        # Rx demand forecast
        f"Predict Rx demand for {sample_drugs[3]} next quarter. "
        f"What's the growth trajectory?",

        # Market landscape
        "Which drugs are currently showing the strongest Rx prescription growth? "
        "Give me the top 5 and explain what's driving them.",

        # Therapeutic area deep dive
        "Give me an overview of the Oncology therapeutic area — "
        "enrollment trends, Rx volumes, and which drugs stand out.",
    ]

    print("\n" + "=" * 65)
    print("CLINICAL TRIAL FORECASTING AGENT — EXAMPLE QUERIES")
    print("=" * 65)

    for i, query in enumerate(queries, 1):
        print(f"\n{'─' * 65}")
        print(f"Query {i} of {len(queries)}:")
        print(f"  {query}")
        print(f"{'─' * 65}")

        t0 = time.time()
        response = agent.chat(query)
        elapsed = time.time() - t0

        print(f"\n{response}")
        print(f"\n  [Response time: {elapsed:.1f}s]")

        # Fresh context per query — avoids cross-contamination between examples
        agent.reset_conversation()

    print(f"\n{'=' * 65}\n")


# ---------------------------------------------------------------------------
# Interactive REPL
# ---------------------------------------------------------------------------

def run_interactive_mode(agent: ClinicalTrialAgent) -> None:
    """
    Launch an interactive session where the user can ask free-form questions.

    Supports multi-turn conversations (context is preserved between turns
    until the user types 'reset'). Special commands:
      exit   — quit the program
      reset  — clear conversation history
      trials — list sample trial IDs
      drugs  — list all available drug names
      stats  — print dataset overview
    """
    print("\n" + "=" * 65)
    print("CLINICAL TRIAL FORECASTING AGENT — INTERACTIVE MODE")
    print("─" * 65)
    print("Commands: exit | reset | trials | drugs | stats")
    print("=" * 65 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not user_input:
            continue

        cmd = user_input.lower()

        if cmd == "exit":
            print("Goodbye.")
            break

        elif cmd == "reset":
            agent.reset_conversation()
            print("Conversation cleared.\n")

        elif cmd == "trials":
            trials = agent.get_available_trials(n=15)
            print(f"Sample trial IDs: {', '.join(trials)}\n")

        elif cmd == "drugs":
            drugs = agent.get_available_drugs()
            print(f"Available drugs ({len(drugs)} total):")
            for i, d in enumerate(drugs, 1):
                print(f"  {i:2d}. {d}")
            print()

        elif cmd == "stats":
            print_dataset_stats(agent.df)

        else:
            t0 = time.time()
            print("\nAgent: ", end="", flush=True)
            response = agent.chat(user_input)
            elapsed = time.time() - t0
            print(response)
            print(f"\n  [{elapsed:.1f}s]\n")


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clinical Trial Forecasting Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Run built-in example queries
  python main.py --interactive      # Start an interactive session
  python main.py --regenerate       # Rebuild the dataset from scratch
  python main.py --stats            # Print dataset overview and exit
  python main.py --model claude-opus-4-6  # Use a specific Claude model
        """,
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Launch interactive REPL mode.",
    )
    parser.add_argument(
        "--regenerate", "-r",
        action="store_true",
        help="Force regeneration of the synthetic dataset.",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print dataset stats and exit.",
    )
    parser.add_argument(
        "--data-dir",
        default=DATA_DIR,
        help=f"Directory for data files (default: {DATA_DIR}).",
    )
    parser.add_argument(
        "--model",
        default="claude-opus-4-6",
        help="Claude model to use (default: claude-opus-4-6).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Optionally purge existing data to force a fresh generation
    if args.regenerate and os.path.exists(args.data_dir):
        shutil.rmtree(args.data_dir)
        logger.info("Removed existing data directory: %s", args.data_dir)

    # Load or generate the dataset
    df = ensure_dataset(args.data_dir)

    if args.stats:
        print_dataset_stats(df)
        sys.exit(0)

    # Validate that the Anthropic API key is set before initializing the agent
    if not os.environ.get("ANTHROPIC_API_KEY"):
        logger.error(
            "ANTHROPIC_API_KEY environment variable is not set. "
            "Export it before running: export ANTHROPIC_API_KEY=sk-ant-..."
        )
        sys.exit(1)

    logger.info("Initializing agent with model=%s", args.model)
    agent = ClinicalTrialAgent(df=df, model=args.model)

    if args.interactive:
        run_interactive_mode(agent)
    else:
        run_example_queries(agent)


if __name__ == "__main__":
    main()
