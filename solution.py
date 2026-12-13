import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from price_extraction.data import (
    NONE,
    VERTICALS,
    check_answer,
    clean_train,
    evaluate,
    macro_f1,
    read_dialogues,
    write_answer,
)
from price_extraction.features import Prepared, prepare
from price_extraction.models import (
    Experiments,
    calibrate,
    cross_validated_decisions,
    decide,
    run_experiments,
)

FINALISTS = ("stacked", "listwise", "blend", "gated", "gated_rules")
DEFAULT_METHOD = "gated_rules"


def coverage(data: Prepared) -> tuple[int, int]:
    candidate_hits = np.bincount(
        data.candidate_dialogue, weights=data.labels, minlength=len(data.dialogues)
    )
    positives = sum(dialogue.target not in (NONE, None) for dialogue in data.dialogues)
    return int((candidate_hits > 0).sum()), positives


def summarize(
    train: Prepared, validation: Prepared, experiments: Experiments
) -> tuple[dict, dict, dict]:
    grouped, validation_scores, thresholds = {}, {}, {}
    val_proposals = experiments.proposals(validation, "val")
    for method, train_proposed in experiments.proposals(train).items():
        oof_predictions = cross_validated_decisions(
            train, train_proposed, experiments.folds
        )
        grouped[method] = evaluate(train.dialogues, oof_predictions)
        thresholds[method] = calibrate(train.dialogues, train_proposed)
        val_predictions = decide(
            validation.dialogues, val_proposals[method], thresholds[method]
        )
        validation_scores[method] = evaluate(validation.dialogues, val_predictions)
    return grouped, validation_scores, thresholds


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract the buyer's price and write a Stepik CSV."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory with train.csv, val.csv and test.csv",
    )
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--method", choices=FINALISTS, default=DEFAULT_METHOD)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also train the tree model without lexical features",
    )
    parser.add_argument(
        "--check-answer", type=Path, help="Check an existing CSV without training"
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    test_dialogues = read_dialogues(args.data_dir / "test.csv")
    if args.check_answer is not None:
        check_answer(args.check_answer, test_dialogues)
        print(f"{args.check_answer}: valid, {len(test_dialogues)} rows")
        return

    start = perf_counter()
    val_dialogues = read_dialogues(args.data_dir / "val.csv")
    source = read_dialogues(args.data_dir / "train.csv")
    train_dialogues = clean_train(source, val_dialogues + test_dialogues)
    train, val, test = map(prepare, (train_dialogues, val_dialogues, test_dialogues))
    print(
        f"Prepared {len(train_dialogues)}/{len(source)} train, "
        f"{len(val_dialogues)} validation and {len(test_dialogues)} test dialogues "
        f"({perf_counter() - start:.1f} s)",
        flush=True,
    )
    for name, split in (("train", train), ("val", val)):
        hits, positives = coverage(split)
        print(f"Candidate coverage ({name}): {hits}/{positives}", flush=True)

    experiments = run_experiments(
        train,
        {"val": val, "test": test},
        args.threads,
        compare=args.compare,
        report=lambda message: print(message, flush=True),
    )
    grouped, validation_scores, thresholds = summarize(train, val, experiments)
    print(
        f"{'method':<12} {'train OOF':>9} {'val macro':>9} "
        + " ".join(f"{vertical:>9}" for vertical in VERTICALS)
    )
    for method, scores in validation_scores.items():
        detailed = " ".join(f"{scores[vertical].f1:9.4f}" for vertical in VERTICALS)
        print(
            f"{method:<12} {macro_f1(grouped[method]):9.4f} {macro_f1(scores):9.4f} {detailed}"
        )

    method = args.method
    proposed = experiments.proposals(test, "test")[method]
    predictions = decide(test.dialogues, proposed, thresholds[method])
    write_answer(args.output, test.dialogues, predictions)
    print(
        f"{args.output}: {len(predictions)} rows, {sum(price != NONE for price in predictions)} prices, {method}"
    )
    print(
        "Thresholds:",
        ", ".join(
            f"{vertical}={thresholds[method][vertical]:.4f}" for vertical in VERTICALS
        ),
    )
    print(f"Total: {perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
