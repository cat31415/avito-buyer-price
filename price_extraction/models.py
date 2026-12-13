from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter
from typing import Callable

import numpy as np
from lightgbm import LGBMClassifier, LGBMRanker
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from .data import NONE, VERTICALS, Dialogue, content_key
from .features import Prepared

SEED = 27
N_FOLDS = 4
FOREIGN_CURRENCY = re.compile(
    r"[$€£₸]|\b(?:usd|eur|доллар\w*|евро|тенге|юан\w*)\b", re.I
)


def fold_assignments(dialogues: list[Dialogue]) -> np.ndarray:
    labels = [
        dialogue.vertical + str(dialogue.target != NONE) for dialogue in dialogues
    ]
    group_codes = {}
    groups = []
    for dialogue in dialogues:
        key = content_key(dialogue, mask_digits=True)
        groups.append(group_codes.setdefault(key, len(group_codes)))
    result = np.empty(len(dialogues), dtype=np.int8)
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for number, (_, held_out) in enumerate(
        cv.split(np.zeros(len(dialogues)), labels, groups)
    ):
        result[held_out] = number
    return result


@dataclass(slots=True)
class LexicalModels:
    local: LogisticRegression
    intent: LogisticRegression
    anchor: LogisticRegression | None
    conversation: LogisticRegression | None


def fit_lexical(
    train: Prepared, included: np.ndarray, *, extended_text: bool
) -> LexicalModels:
    candidate_rows = included[train.candidate_dialogue]
    turn_rows = included[train.turn_dialogue]
    local = LogisticRegression(
        C=0.075, solver="liblinear", max_iter=160, random_state=SEED
    )
    intent = LogisticRegression(
        C=0.115, solver="liblinear", max_iter=160, random_state=SEED
    )
    local.fit(train.local[candidate_rows], train.labels[candidate_rows])
    intent.fit(train.intent[turn_rows], train.turn_labels[turn_rows])
    anchor = None
    conversation = None
    if extended_text:
        representative = train.anchor_representative
        valid_anchor = candidate_rows[representative]
        valid_dialogue = included & (train.sizes > 0)
        anchor = LogisticRegression(
            C=0.09, solver="liblinear", max_iter=160, random_state=SEED
        )
        conversation = LogisticRegression(
            C=0.075, solver="liblinear", max_iter=160, random_state=SEED
        )
        anchor.fit(
            train.local[representative[valid_anchor]], train.anchor_labels[valid_anchor]
        )
        conversation.fit(
            train.conversation[valid_dialogue], train.dialogue_labels[valid_dialogue]
        )
    return LexicalModels(local, intent, anchor, conversation)


def lexical_scores(models: LexicalModels, data: Prepared) -> np.ndarray:
    if not len(data.text):
        return np.empty((0, 4 if models.anchor is not None else 2), dtype=np.float32)
    scores = [
        models.local.decision_function(data.local),
        models.intent.decision_function(data.intent)[data.turn_lookup],
    ]
    if models.anchor is not None and models.conversation is not None:
        scores += [
            models.anchor.decision_function(data.local[data.anchor_representative])[
                data.anchor_lookup
            ],
            models.conversation.decision_function(data.conversation)[
                data.candidate_dialogue
            ],
        ]
    return np.column_stack(scores).astype(np.float32)


def with_lexical(data: Prepared, scores: np.ndarray) -> np.ndarray:
    local, intent = scores[:, :2].T
    max_dialogue = np.full(len(data.dialogues), -np.inf, dtype=np.float32)
    max_turn = np.full(len(data.turn_dialogue), -np.inf, dtype=np.float32)
    max_intent = np.full(len(data.dialogues), -np.inf, dtype=np.float32)
    np.maximum.at(max_dialogue, data.candidate_dialogue, local)
    np.maximum.at(max_turn, data.turn_lookup, local)
    np.maximum.at(max_intent, data.candidate_dialogue, intent)
    return np.column_stack(
        (
            data.dense,
            local,
            intent,
            scores[:, 2:],
            local - max_dialogue[data.candidate_dialogue],
            local - max_turn[data.turn_lookup],
            intent - max_intent[data.candidate_dialogue],
            max_dialogue[data.candidate_dialogue],
        )
    )


def parameters(threads: int) -> dict:
    return {
        "n_estimators": 320,
        "learning_rate": 0.049,
        "num_leaves": 23,
        "min_child_samples": 24,
        "colsample_bytree": 0.84,
        "subsample": 0.9,
        "subsample_freq": 1,
        "max_bin": 127,
        "reg_lambda": 3.5,
        "n_jobs": threads,
        "random_state": SEED,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }


def row_weights(data: Prepared) -> np.ndarray:
    settings = {"Goods": 1.0, "Transport": 1.0, "Realty": 1.15, "Services": 1.4}
    return np.asarray(
        [settings[dialogue.vertical] for dialogue in data.dialogues], dtype=np.float32
    )


def rank_input(
    data: Prepared, features: np.ndarray, selected: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sizes = data.sizes[selected & (data.sizes > 0)]
    group_end = np.cumsum(sizes + 1) - 1
    null_rows = np.zeros(int((sizes + 1).sum()), dtype=bool)
    null_rows[group_end] = True
    chosen = selected[data.candidate_dialogue]
    ranked = np.zeros((len(null_rows), features.shape[1] + 2), dtype=np.float32)
    ranked[~null_rows, :-2] = features[chosen]
    ranked[:, -2] = np.repeat(sizes, sizes + 1)
    ranked[null_rows, -1] = 1
    if group_end.size:
        starts = np.r_[0, group_end[:-1] + 1]
        shared = [
            0,
            1,
            2,
            3,
            data.columns.index("dialogue_length"),
            data.columns.index("seller_anchors"),
        ]
        ranked[np.ix_(group_end, shared)] = ranked[np.ix_(starts, shared)]
        ranked[null_rows, -3] = ranked[starts, -3]
    labels = np.zeros(len(null_rows), dtype=np.uint8)
    labels[~null_rows] = data.labels[chosen]
    matching = np.bincount(
        data.candidate_dialogue, weights=data.labels, minlength=len(data.dialogues)
    )
    labels[null_rows] = matching[selected & (data.sizes > 0)] == 0
    return ranked, labels, sizes, null_rows


@dataclass(slots=True)
class TreeModels:
    stacked: LGBMClassifier
    listwise: LGBMRanker
    dense: LGBMClassifier | None


def fit_trees(
    data: Prepared,
    features: np.ndarray,
    selected: np.ndarray,
    threads: int,
    *,
    compare: bool,
) -> TreeModels:
    chosen = selected[data.candidate_dialogue]
    weights = row_weights(data)
    candidate_weights = weights[data.candidate_dialogue[chosen]]
    stacked = LGBMClassifier(**parameters(threads))
    stacked.fit(features[chosen], data.labels[chosen], sample_weight=candidate_weights)

    ranked, labels, sizes, _ = rank_input(data, features, selected)
    listwise = LGBMRanker(objective="rank_xendcg", **parameters(threads))
    rank_weights = np.repeat(weights[selected & (data.sizes > 0)], sizes + 1)
    listwise.fit(ranked, labels, group=sizes + 1, sample_weight=rank_weights)

    dense = None
    if compare:
        dense = LGBMClassifier(**parameters(threads))
        dense.fit(
            data.dense[chosen], data.labels[chosen], sample_weight=candidate_weights
        )
    return TreeModels(stacked, listwise, dense)


def tree_scores(
    models: TreeModels,
    data: Prepared,
    features: np.ndarray,
    selected: np.ndarray,
    threads: int,
) -> dict[str, np.ndarray]:
    chosen = selected[data.candidate_dialogue]
    if not chosen.any():
        names = ["stacked", "listwise"] + (
            ["dense"] if models.dense is not None else []
        )
        return {name: np.empty(0) for name in names}
    stacked = models.stacked.booster_.predict(
        features[chosen], raw_score=True, num_threads=threads
    )
    ranked, _, sizes, null_rows = rank_input(data, features, selected)
    relevance = models.listwise.booster_.predict(ranked, num_threads=threads)
    listwise = relevance[~null_rows] - np.repeat(relevance[null_rows], sizes)
    result = {"stacked": stacked, "listwise": listwise}
    if models.dense is not None:
        result["dense"] = models.dense.booster_.predict(
            data.dense[chosen], raw_score=True, num_threads=threads
        )
    return result


def different_scores(
    raw: dict[str, np.ndarray], data: Prepared, text: np.ndarray
) -> dict[str, np.ndarray]:
    return {
        "rules": data.rule_scores,
        "lexical": text[:, 0],
        **raw,
        "blend": 0.7 * raw["stacked"] + 0.3 * raw["listwise"],
    }


@dataclass(slots=True)
class Experiments:
    oof: dict[str, np.ndarray]
    external: dict[str, dict[str, np.ndarray]]
    folds: np.ndarray
    calibrated: dict[str, tuple[Proposed, dict[str, Proposed]]]

    def proposals(self, data: Prepared, split: str = "train") -> dict[str, Proposed]:
        raw = self.oof if split == "train" else self.external[split]
        return {
            **{key: propose(data, scores) for key, scores in raw.items()},
            **{
                key: train if split == "train" else external[split]
                for key, (train, external) in self.calibrated.items()
            },
        }


def run_experiments(
    train: Prepared,
    external: dict[str, Prepared],
    threads: int,
    *,
    compare: bool = True,
    extended_text: bool = True,
    report: Callable[[str], None] = print,
) -> Experiments:
    folds = fold_assignments(train.dialogues)
    candidate_folds = folds[train.candidate_dialogue]
    fold_ids = range(N_FOLDS)
    oof_text = np.empty((len(train.text), 4 if extended_text else 2), dtype=np.float32)
    outer_predictions = {}
    start = perf_counter()
    for first, second in combinations(fold_ids, 2):
        included = (folds != first) & (folds != second)
        outer_predictions[first, second] = lexical_scores(
            fit_lexical(train, included, extended_text=extended_text), train
        )
    report(f"Inner text splits complete ({perf_counter() - start:.1f} s)")

    oof_trees = {}
    for outer in fold_ids:
        selected = folds != outer
        held_out = candidate_folds == outer
        start = perf_counter()
        oof_text[held_out] = lexical_scores(
            fit_lexical(train, selected, extended_text=extended_text), train
        )[held_out]
        text = oof_text.copy()
        for inner in fold_ids:
            if inner != outer:
                key = (min(inner, outer), max(inner, outer))
                indices = candidate_folds == inner
                text[indices] = outer_predictions[key][indices]
        features = with_lexical(train, text)
        models = fit_trees(train, features, selected, threads, compare=compare)
        predictions = tree_scores(models, train, features, ~selected, threads)
        for name, values in predictions.items():
            oof_trees.setdefault(name, np.empty(len(train.text)))[held_out] = values
        report(
            f"Outer fold {outer + 1}/{N_FOLDS} complete ({perf_counter() - start:.1f} s)"
        )

    start = perf_counter()
    all_train = np.ones(len(train.dialogues), dtype=bool)
    full_models = fit_trees(
        train, with_lexical(train, oof_text), all_train, threads, compare=compare
    )
    full_text = fit_lexical(train, all_train, extended_text=extended_text)
    results = {}
    for name, data in external.items():
        text = lexical_scores(full_text, data)
        predictions = tree_scores(
            full_models,
            data,
            with_lexical(data, text),
            np.ones(len(data.dialogues), dtype=bool),
            threads,
        )
        results[name] = different_scores(predictions, data, text)
    report(f"Full refit complete ({perf_counter() - start:.1f} s)")
    oof = different_scores(oof_trees, train, oof_text)
    calibrated = {
        "gated": fit_gate(train, oof, folds, external, results),
        "gated_rules": fit_gate(train, oof, folds, external, results, use_rules=True),
    }
    return Experiments(oof, results, folds, calibrated)


@dataclass(slots=True)
class Proposed:
    text: tuple[str, ...]
    score: np.ndarray


def propose(data: Prepared, scores: np.ndarray) -> Proposed:
    best_text = []
    confidence = []
    for start, stop in zip(data.offsets[:-1], data.offsets[1:], strict=True):
        if start == stop:
            best_text.append(NONE)
            confidence.append(-np.inf)
        else:
            best = int(start + np.argmax(scores[start:stop]))
            best_text.append(data.text[best])
            confidence.append(scores[best])
    return Proposed(tuple(best_text), np.asarray(confidence))


def gate_input(
    data: Prepared, scores: dict[str, np.ndarray], *, use_rules: bool = False
) -> tuple[Proposed, np.ndarray]:
    features = np.zeros((len(data.dialogues), 10))
    if not len(data.text):
        return propose(data, scores["blend"]), features
    if use_rules:
        columns = {name: data.dense[:, i] for i, name in enumerate(data.columns)}
        monetary = (columns["has_scale"] > 0) | (columns["currency"] > 0)
        direct = (
            np.minimum.reduce(
                [
                    columns[key]
                    for key in (
                        "left_pay",
                        "left_budget",
                        "right_buy",
                        "left_buy",
                        "right_pay",
                    )
                ]
            )
            <= 5
        )
        excluded = (
            np.minimum.reduce(
                [
                    columns[key]
                    for key in (
                        "left_discount",
                        "left_delivery",
                        "left_exchange",
                        "left_refuse",
                    )
                ]
            )
            <= 6
        )
        foreign = np.fromiter(
            (bool(FOREIGN_CURRENCY.search(text)) for text in data.text), dtype=bool
        )
        explicit_offer = (
            monetary & direct & ~excluded & ~foreign & (columns["range_left"] == 0)
        )
        amount, message = columns["log_amount"], columns["position"]

    texts = [NONE] * len(data.dialogues)
    confidence = np.full(len(data.dialogues), -np.inf)
    blend = scores["blend"]
    for index, (start, stop) in enumerate(
        zip(data.offsets[:-1], data.offsets[1:], strict=True)
    ):
        candidates = np.arange(start, stop)
        if use_rules:
            candidates = candidates[~data.discount_amount[candidates]]
        if not candidates.size:
            continue
        best = candidates[np.argmax(blend[candidates])]
        if use_rules and explicit_offer[best]:
            higher = candidates[
                explicit_offer[candidates]
                & (message[candidates] != message[best])
                & (amount[candidates] > amount[best] + 0.002)
                & (amount[candidates] - amount[best] < 0.85)
                & (blend[candidates] >= max(blend[best] - 2, -0.8))
            ]
            if higher.size:
                best = max(higher, key=lambda i: (amount[i], blend[i]))

        texts[index] = data.text[best]
        confidence[index] = blend[best]
        distinct = np.fromiter(
            (data.text[candidate] != texts[index] for candidate in candidates),
            dtype=bool,
        )
        margins = [
            scores[key][best] - scores[key][candidates[distinct]].max()
            if distinct.any()
            else 2.0
            for key in ("stacked", "listwise", "blend")
        ]
        features[index] = (
            scores["blend"][best] / 3,
            scores["stacked"][best] / 3,
            scores["listwise"][best] / 3,
            scores["lexical"][best] / 4,
            *(np.clip(margins, -5, 5) / 3),
            distinct.any(),
            np.log1p(len(candidates)) / 2,
            np.log1p((~distinct).sum()) / 2,
        )
    return Proposed(tuple(texts), confidence), features


def fit_gate(
    train: Prepared,
    oof: dict[str, np.ndarray],
    folds: np.ndarray,
    external: dict[str, Prepared],
    scored: dict[str, dict[str, np.ndarray]],
    *,
    use_rules: bool = False,
) -> tuple[Proposed, dict[str, Proposed]]:
    original, features = gate_input(train, oof, use_rules=use_rules)
    has_candidate = np.isfinite(original.score)
    correct = np.asarray(
        [
            guess == d.target
            for guess, d in zip(original.text, train.dialogues, strict=True)
        ]
    )
    confidence = np.full(len(train.dialogues), -np.inf)
    for fold in range(N_FOLDS):
        fitting = (folds != fold) & has_candidate
        held_out = (folds == fold) & has_candidate
        judge = LogisticRegression(C=0.15, solver="liblinear", random_state=SEED)
        judge.fit(features[fitting], correct[fitting])
        confidence[held_out] = judge.decision_function(features[held_out])

    judge = LogisticRegression(C=0.15, solver="liblinear", random_state=SEED)
    judge.fit(features[has_candidate], correct[has_candidate])
    result = {}
    for name, data in external.items():
        proposal, rows = gate_input(data, scored[name], use_rules=use_rules)
        available = np.isfinite(proposal.score)
        estimated = np.full(len(data.dialogues), -np.inf)
        if available.any():
            estimated[available] = judge.decision_function(rows[available])
        result[name] = Proposed(proposal.text, estimated)
    return Proposed(original.text, confidence), result


def threshold_grid(scores: np.ndarray) -> np.ndarray:
    unique = np.unique(scores[np.isfinite(scores)])
    if not len(unique):
        return np.asarray([0.0])
    return np.r_[unique[0] - 1, 0.5 * (unique[:-1] + unique[1:]), unique[-1] + 1]


def f1_curve(
    scores: np.ndarray, exact: np.ndarray, actual: int, thresholds: np.ndarray
) -> np.ndarray:
    order = np.argsort(-scores[np.isfinite(scores)], kind="stable")
    confidence = scores[np.isfinite(scores)][order]
    correct = exact[np.isfinite(scores)][order]
    n_predicted = np.searchsorted(-confidence, -thresholds, side="right")
    hits = np.r_[0, np.cumsum(correct)][n_predicted]
    return 2 * hits / np.maximum(n_predicted + actual, 1)


def center_best(grid: np.ndarray, quality: np.ndarray) -> float:
    almost_best = grid[quality >= quality.max() - 0.0005]
    return float(almost_best[len(almost_best) // 2])


def calibrate(
    dialogues: list[Dialogue], proposed: Proposed, *, shrinkage: float = 130
) -> dict[str, float]:
    actual = np.asarray([dialogue.target != NONE for dialogue in dialogues])
    exact = (
        np.asarray(
            [
                text == dialogue.target
                for text, dialogue in zip(proposed.text, dialogues, strict=True)
            ]
        )
        & actual
    )
    categories = np.asarray([dialogue.vertical for dialogue in dialogues])
    grid = threshold_grid(proposed.score)
    scores_by_vertical = []
    for vertical in VERTICALS:
        inside = categories == vertical
        scores_by_vertical.append(
            f1_curve(
                proposed.score[inside], exact[inside], int(actual[inside].sum()), grid
            )
        )
    global_threshold = center_best(grid, np.mean(scores_by_vertical, axis=0))
    thresholds = {}
    for vertical, quality in zip(VERTICALS, scores_by_vertical, strict=True):
        n_actual = int(actual[categories == vertical].sum())
        strength = n_actual / (n_actual + shrinkage)
        local = center_best(grid, quality)
        thresholds[vertical] = strength * local + (1 - strength) * global_threshold
    return thresholds


def decide(
    dialogues: list[Dialogue], proposed: Proposed, thresholds: dict[str, float]
) -> list[str]:
    return [
        text if score >= thresholds[dialogue.vertical] else NONE
        for dialogue, text, score in zip(
            dialogues, proposed.text, proposed.score, strict=True
        )
    ]


def cross_validated_decisions(
    data: Prepared, proposed: Proposed, folds: np.ndarray
) -> list[str]:
    predictions = [NONE] * len(data.dialogues)
    for fold in range(N_FOLDS):
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        thresholds = calibrate(
            [data.dialogues[index] for index in train],
            Proposed(
                tuple(proposed.text[index] for index in train), proposed.score[train]
            ),
        )
        for index in test:
            dialogue = data.dialogues[index]
            if proposed.score[index] >= thresholds[dialogue.vertical]:
                predictions[index] = proposed.text[index]
    return predictions
