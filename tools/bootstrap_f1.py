"""Compute bootstrap confidence intervals of the F1 score of selected runs.

Run from the experiments folder:
    uv run --frozen python ../tools/bootstrap_f1.py
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from avcore import results

RESULTS_DIR = Path(__file__).resolve().parents[1] / "experiments" / "results"
RUNS_DIR = RESULTS_DIR / "runs"
OUTPUT_FILE = RESULTS_DIR / "tables" / "bootstrap_f1.csv"

RESAMPLES = 10_000
SEED = 42
CONFIDENCE_LEVEL = 95  # percent

# The best run of every text representation and fine-tuned transformer, sorted by F1
COMPARED_RUNS = [
    "JP_ModernBERT-large_classification_head_v2",
    "JP_longformer-base-4096_classification_head_v2",
    "JP_bigbird-roberta-base_classification_head_v2",
    "JP_traditional_word_TF-IDF_absolute_difference_logistic_regression_v2",
    "JP_traditional_word_BOW_absolute_difference_linear_svc_v2",
    "JP_graph_isg_element-wise_logistic_regression_v2",
]

logger = logging.getLogger(__name__)


def load_predictions(run_names: list[str]) -> pd.DataFrame:
    """Load the test predictions of several runs, joined by the pair id.

    Args:
        run_names: Names of the run folders.

    Returns:
        Columns id, same (1 = same author) and one column of predictions per run.

    Raises:
        ValueError: If the runs do not hold the same pairs with the same labels.
    """
    first_run_df = results.read_test_predictions(RUNS_DIR / run_names[0])
    predictions_df = first_run_df[["id", "same"]]
    pair_count = len(predictions_df)

    for run_name in run_names:
        run_df = results.read_test_predictions(RUNS_DIR / run_name)
        run_df = run_df[["id", "same", "pred"]].rename(columns={"pred": run_name})
        predictions_df = predictions_df.merge(
            run_df, on=["id", "same"], validate="one_to_one"
        )
        if len(run_df) != pair_count or len(predictions_df) != pair_count:
            raise ValueError(f"{run_name} holds different pairs or labels")
    return predictions_df

def bootstrap_f1(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Compute the F1 score of every run on resampled test sets.

    Args:
        predictions_df: The table from load_predictions.

    Returns:
        The F1 scores in percent, one row per resample and one column per run.
    """
    generator = np.random.default_rng(SEED)
    pair_count = len(predictions_df)
    rows = []
    for _ in range(RESAMPLES):
        # All runs are scored on the same drawn pairs, so their order can be compared
        sample_df = predictions_df.sample(
            n=pair_count, replace=True, random_state=generator
        )
        row = {}
        for run_name in COMPARED_RUNS:
            row[run_name] = 100 * f1_score(sample_df["same"], sample_df[run_name])
        rows.append(row)
    return pd.DataFrame(rows)

def count_same_order(scores_df: pd.DataFrame) -> int:
    """Count the resamples in which the runs rank the same as in COMPARED_RUNS.

    Args:
        scores_df: The table from bootstrap_f1.

    Returns:
        The number of resamples with the same order.
    """
    same_order_count = 0
    for _, scores in scores_df.iterrows():
        ranking = scores.sort_values(ascending=False).index.to_list()
        if ranking == COMPARED_RUNS:
            same_order_count += 1
    return same_order_count

def main() -> int:
    """Write the confidence interval of the F1 score of every compared run.

    Returns:
        0 once the file is written.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    predictions_df = load_predictions(COMPARED_RUNS)
    scores_df = bootstrap_f1(predictions_df)

    # Half of the scores outside the interval lies below it and half above it
    tail = (100 - CONFIDENCE_LEVEL) / 2
    rows = []
    for run_name in COMPARED_RUNS:
        f1 = 100 * f1_score(predictions_df["same"], predictions_df[run_name])
        lower, upper = np.percentile(scores_df[run_name], [tail, 100 - tail])
        rows.append({"run_name": run_name, "f1": f1, "lower": lower, "upper": upper})
        logger.info(run_name)
        logger.info(
            f"  F1 {f1:.1f}, {CONFIDENCE_LEVEL} % interval {lower:.1f} to {upper:.1f}"
        )

    same_order_count = count_same_order(scores_df)
    logger.info(f"same order in {same_order_count} of {RESAMPLES} resamples")

    intervals_df = pd.DataFrame(rows)
    intervals_df.to_csv(OUTPUT_FILE, index=False, lineterminator="\n")
    logger.info(f"written {OUTPUT_FILE.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())