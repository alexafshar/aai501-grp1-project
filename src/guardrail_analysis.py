"""Simulate task T17 local-first fallback thresholds on the T12 test set.

Run from the project root:
    python src/guardrail_analysis.py

The simulation uses the random-forest hallucination probability from T12.
GPT-4 outputs for the same source and task are used as observed fallback
outcomes and token-cost proxies.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_FILE = PROJECT_ROOT / "results/predictions.csv"
TOKEN_FILE = PROJECT_ROOT / "data/processed/T05_token_counts.csv"
CONFIG_FILE = PROJECT_ROOT / "T06_config.yaml"
CURVE_FILE = PROJECT_ROOT / "results/T17_threshold_curve.csv"
SUMMARY_FILE = PROJECT_ROOT / "results/T17_optimal_thresholds.csv"
FIGURE_FILE = PROJECT_ROOT / "results/figures/T17_cost_curve.png"

LOCAL_MODELS = (
    "llama-2-7b-chat",
    "llama-2-13b-chat",
    "llama-2-70b-chat",
    "mistral-7B-instruct",
)


def load_inputs():
    """Load predictions, token counts, and assumptions; validate all joins."""
    for path in (PREDICTIONS_FILE, TOKEN_FILE, CONFIG_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required T17 input is missing: {path}")

    predictions = pd.read_csv(PREDICTIONS_FILE)
    tokens = pd.read_csv(TOKEN_FILE)
    with CONFIG_FILE.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    required_predictions = {
        "id", "source_id", "task_type", "llm", "hallucinated", "prob_rf"
    }
    if not required_predictions.issubset(predictions.columns):
        raise ValueError(
            f"T12 predictions must include {sorted(required_predictions)}"
        )
    required_tokens = {"id", "model", "input_tokens", "output_tokens"}
    if not required_tokens.issubset(tokens.columns):
        raise ValueError(f"T05 token file must include {sorted(required_tokens)}")
    if predictions["id"].duplicated().any() or tokens["id"].duplicated().any():
        raise ValueError("T17 requires one prediction and token row per response ID.")

    predictions["hallucinated"] = pd.to_numeric(
        predictions["hallucinated"], errors="raise"
    )
    predictions["prob_rf"] = pd.to_numeric(predictions["prob_rf"], errors="raise")
    if not predictions["hallucinated"].isin([0, 1]).all():
        raise ValueError("T12 hallucination labels must be binary (0 or 1).")
    if not predictions["prob_rf"].between(0, 1).all():
        raise ValueError("Random-forest probabilities must be between zero and one.")
    if not set(LOCAL_MODELS).issubset(set(predictions["llm"])):
        raise ValueError("T12 predictions are missing one or more local models.")

    data = predictions.merge(
        tokens,
        on="id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if (data["_merge"] != "both").any():
        missing_ids = int((data["_merge"] != "both").sum())
        raise ValueError(f"T05 has no token counts for {missing_ids} T12 predictions.")
    data = data.drop(columns="_merge")
    if not data["llm"].eq(data["model"]).all():
        raise ValueError("T12 model names do not match T05 model names by response ID.")

    fallback_model = config["guardrail"]["fallback_model"]
    fallback = data.loc[
        data["llm"].eq(fallback_model),
        [
            "source_id", "task_type", "input_tokens", "output_tokens",
            "hallucinated",
        ],
    ].rename(
        columns={
            "input_tokens": "fallback_input_tokens",
            "output_tokens": "fallback_output_tokens",
            "hallucinated": "fallback_hallucinated",
        }
    )
    if fallback.duplicated(["source_id", "task_type"]).any():
        raise ValueError(
            "GPT-4 fallback rows are not unique by source_id and task_type."
        )

    local = data.loc[data["llm"].isin(LOCAL_MODELS)].merge(
        fallback,
        on=["source_id", "task_type"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    if (local["_merge"] != "both").any():
        missing = int((local["_merge"] != "both").sum())
        raise ValueError(
            f"No observed GPT-4 fallback for {missing} local-model test responses."
        )
    local = local.drop(columns="_merge")
    for column in (
        "input_tokens", "output_tokens", "fallback_input_tokens",
        "fallback_output_tokens", "fallback_hallucinated",
    ):
        local[column] = pd.to_numeric(local[column], errors="raise")
    if local[
        [
            "input_tokens", "output_tokens", "fallback_input_tokens",
            "fallback_output_tokens",
        ]
    ].isna().any().any():
        raise ValueError("T05 input and output token counts must not be missing.")
    if local["fallback_hallucinated"].isna().any() or not local[
        "fallback_hallucinated"
    ].isin([0, 1]).all():
        raise ValueError("Observed GPT-4 fallback labels must be binary.")

    return local, config


def simulate_thresholds(data, config):
    """Evaluate every distinct RF threshold for each local model."""
    fallback_model = config["guardrail"]["fallback_model"]
    fallback_price = config["models"][fallback_model]
    classifier_cost = float(config["classifier_cost_per_check"])
    miss_cost = float(config["guardrail"]["miss_cost_usd"])
    rows = []

    for model in LOCAL_MODELS:
        group = data.loc[data["llm"].eq(model)].copy()
        if group.empty:
            raise ValueError(f"No test-set predictions found for {model}.")

        model_price = config["models"][model]
        local_cost = (
            group["input_tokens"].to_numpy() * float(model_price["input"])
            + group["output_tokens"].to_numpy() * float(model_price["output"])
        ) / 1_000_000
        fallback_cost = (
            group["fallback_input_tokens"].to_numpy()
            * float(fallback_price["input"])
            + group["fallback_output_tokens"].to_numpy()
            * float(fallback_price["output"])
        ) / 1_000_000
        scores = group["prob_rf"].to_numpy()
        original_labels = group["hallucinated"].to_numpy(dtype=int)
        fallback_labels = group["fallback_hallucinated"].to_numpy(dtype=int)
        thresholds = np.append(np.unique(scores), np.nextafter(1.0, np.inf))

        for threshold in thresholds:
            flagged = scores >= threshold
            final_labels = np.where(flagged, fallback_labels, original_labels)
            final_hallucinations = int(final_labels.sum())
            fallback_count = int(flagged.sum())
            local_generation_total = float(local_cost.sum())
            fallback_generation_total = float(fallback_cost[flagged].sum())
            classifier_total = classifier_cost * len(group)
            miss_penalty = miss_cost * final_hallucinations
            total_cost = (
                local_generation_total
                + fallback_generation_total
                + classifier_total
                + miss_penalty
            )
            trustworthy_count = len(group) - final_hallucinations
            rows.append(
                {
                    "model": model,
                    "threshold": float(threshold),
                    "responses": len(group),
                    "initial_hallucinations": int(original_labels.sum()),
                    "fallback_count": fallback_count,
                    "fallback_rate": fallback_count / len(group),
                    "fallback_hallucinations": int(fallback_labels[flagged].sum()),
                    "final_hallucinations": final_hallucinations,
                    "final_hallucination_rate": final_hallucinations / len(group),
                    "local_generation_cost_usd": local_generation_total,
                    "fallback_generation_cost_usd": fallback_generation_total,
                    "classifier_cost_usd": classifier_total,
                    "miss_penalty_usd": miss_penalty,
                    "total_scenario_cost_usd": total_cost,
                    "scenario_cost_per_answer_usd": total_cost / len(group),
                    "cost_per_trustworthy_answer_usd": (
                        total_cost / trustworthy_count
                        if trustworthy_count
                        else float("nan")
                    ),
                }
            )

    return pd.DataFrame(rows)


def summarize_optima(curve):
    """Select the minimum-cost threshold, preferring fewer fallbacks on ties."""
    summaries = []
    for model, group in curve.groupby("model", sort=True):
        minimum_cost = group["total_scenario_cost_usd"].min()
        tied = group.loc[
            np.isclose(group["total_scenario_cost_usd"], minimum_cost)
        ].sort_values("threshold", ascending=False)
        best = tied.iloc[0].copy()
        no_guardrail = group.loc[
            group["fallback_count"].eq(0)
        ].sort_values("threshold", ascending=False).iloc[0]
        best["no_guardrail_scenario_cost_usd"] = float(
            no_guardrail["total_scenario_cost_usd"]
        )
        best["cost_savings_vs_no_guardrail_usd"] = float(
            no_guardrail["total_scenario_cost_usd"] - best["total_scenario_cost_usd"]
        )
        summaries.append(best)
    return pd.DataFrame(summaries).reset_index(drop=True)


def plot_cost_curves(curve, summary, output_path=FIGURE_FILE):
    """Plot scenario cost and residual hallucination rate by threshold."""
    models = list(LOCAL_MODELS)
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False)
    for axis, model in zip(axes.flat, models):
        model_curve = curve.loc[curve["model"].eq(model)].sort_values("threshold")
        best = summary.loc[summary["model"].eq(model)].iloc[0]
        axis.plot(
            model_curve["threshold"],
            model_curve["scenario_cost_per_answer_usd"],
            color="#1f77b4",
            linewidth=1.8,
            label="Scenario cost / answer",
        )
        axis.axvline(
            best["threshold"],
            color="#d62728",
            linestyle="--",
            linewidth=1.2,
            label=f"Best threshold = {best['threshold']:.3f}",
        )
        axis.set_title(model)
        axis.set_xlabel("Random-forest hallucination threshold")
        axis.set_ylabel("Scenario cost per answer (USD)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8, loc="best")
    figure.suptitle(
        "T17: Local-first GPT-4 fallback cost by classifier threshold",
        fontsize=14,
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_analysis():
    """Calculate threshold curves and optimal policies from project inputs."""
    data, config = load_inputs()
    curve = simulate_thresholds(data, config)
    summary = summarize_optima(curve)
    return curve, summary


def main():
    """Write threshold results and a plot for task T17."""
    curve, summary = run_analysis()
    CURVE_FILE.parent.mkdir(parents=True, exist_ok=True)
    curve.to_csv(CURVE_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)
    plot_cost_curves(curve, summary)
    columns = [
        "model", "threshold", "responses", "fallback_count", "fallback_rate",
        "final_hallucination_rate", "scenario_cost_per_answer_usd",
        "cost_per_trustworthy_answer_usd", "cost_savings_vs_no_guardrail_usd",
    ]
    print(f"Saved threshold curve: {CURVE_FILE}")
    print(f"Saved optimal thresholds: {SUMMARY_FILE}")
    print(f"Saved cost plot: {FIGURE_FILE}")
    print(summary[columns].to_string(index=False, float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    main()
