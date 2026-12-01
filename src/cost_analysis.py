"""Calculate generation and answer-checking costs for project task T14.

Run from the project root:
    python src/cost_analysis.py

Reads T05 token counts, T07 labels, and prices from T06_config.yaml. Writes
model-level workflow costs to data/processed/T14_cost_by_model.csv.
"""

from pathlib import Path

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOKEN_FILE = PROJECT_ROOT / "data/processed/T05_token_counts.csv"
FEATURE_FILE = PROJECT_ROOT / "data/processed/features.csv"
CONFIG_FILE = PROJECT_ROOT / "T06_config.yaml"
OUTPUT_FILE = PROJECT_ROOT / "data/processed/T14_cost_by_model.csv"


def load_inputs():
    """Load inputs and reject incomplete or inconsistent analysis data."""
    for path in (TOKEN_FILE, FEATURE_FILE, CONFIG_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required T14 input is missing: {path}")

    tokens = pd.read_csv(TOKEN_FILE)
    features = pd.read_csv(FEATURE_FILE, usecols=["id", "hallucinated"])
    with CONFIG_FILE.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    required_tokens = {"id", "model", "input_tokens", "output_tokens"}
    if not required_tokens.issubset(tokens.columns):
        raise ValueError(f"T05 token file must include {sorted(required_tokens)}")
    if tokens["id"].duplicated().any() or features["id"].duplicated().any():
        raise ValueError("T14 requires one token row and one label per response id.")

    data = tokens.merge(
        features,
        on="id",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    unmatched = data["_merge"] != "both"
    if unmatched.any():
        raise ValueError(
            f"T05/T07 response IDs do not match ({int(unmatched.sum())} unmatched)."
        )
    data = data.drop(columns="_merge")

    for column in ("input_tokens", "output_tokens", "hallucinated"):
        data[column] = pd.to_numeric(data[column], errors="raise")
    if data[["input_tokens", "output_tokens", "hallucinated"]].isna().any().any():
        raise ValueError("Token counts and hallucination labels must not be missing.")
    if (data[["input_tokens", "output_tokens"]] < 0).any().any():
        raise ValueError("Token counts cannot be negative.")
    if not data["hallucinated"].isin([0, 1]).all():
        raise ValueError("T07 hallucinated labels must be binary (0 or 1).")

    unknown_models = sorted(set(data["model"]) - set(config["models"]))
    if unknown_models:
        raise ValueError(f"Missing T06 prices for models: {unknown_models}")
    return data, config


def calculate_costs():
    """Return one row per model and checking strategy, with USD cost metrics."""
    data, config = load_inputs()
    model_rows = []

    for model, group in data.groupby("model", sort=True):
        pricing = config["models"][model]
        input_price = float(pricing["input"])
        output_price = float(pricing["output"])
        generation_cost = (
            group["input_tokens"] * input_price
            + group["output_tokens"] * output_price
        ) / 1_000_000
        trustworthy_count = int((group["hallucinated"] == 0).sum())
        response_count = len(group)
        judge_input_tokens = (
            group["input_tokens"]
            + group["output_tokens"]
            + int(config["judge_overhead"]["instruction_tokens"])
        )
        judge_output_tokens = int(config["judge_overhead"]["output_tokens"])

        strategies = [
            ("generation_only", pd.Series(0.0, index=group.index), 0.0),
        ]
        for strategy, judge_key in (
            ("gpt4_judge", "llm_judge_gpt4"),
            ("current_llm_judge", "llm_judge_current"),
        ):
            judge = config["judges"][judge_key]
            judge_cost = (
                judge_input_tokens * float(judge["input"])
                + judge_output_tokens * float(judge["output"])
            ) / 1_000_000
            strategies.append((strategy, judge_cost, float(judge_cost.mean())))

        classifier_cost = float(config["classifier_cost_per_check"])
        strategies.append(
            (
                "classifier",
                pd.Series(classifier_cost, index=group.index),
                classifier_cost,
            )
        )

        for strategy, evaluation_costs, evaluation_cost_per_check in strategies:
            total_generation_cost = float(generation_cost.sum())
            total_evaluation_cost = float(evaluation_costs.sum())
            total_cost = total_generation_cost + total_evaluation_cost
            model_rows.append(
                {
                    "model": model,
                    "evaluation_method": strategy,
                    "responses": response_count,
                    "trustworthy_responses": trustworthy_count,
                    "hallucination_rate": float(group["hallucinated"].mean()),
                    "mean_input_tokens": float(group["input_tokens"].mean()),
                    "mean_output_tokens": float(group["output_tokens"].mean()),
                    "generation_cost_usd": total_generation_cost,
                    "evaluation_cost_usd": total_evaluation_cost,
                    "evaluation_cost_per_check_usd": evaluation_cost_per_check,
                    "total_cost_usd": total_cost,
                    "cost_per_answer_usd": total_cost / response_count,
                    "cost_per_trustworthy_answer_usd": (
                        total_cost / trustworthy_count
                        if trustworthy_count
                        else float("nan")
                    ),
                }
            )

    return pd.DataFrame(model_rows)


def main():
    """Calculate, save, and print T14 cost estimates."""
    summary = calculate_costs()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved T14 cost estimates to {OUTPUT_FILE}")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.8f}"))


if __name__ == "__main__":
    main()
