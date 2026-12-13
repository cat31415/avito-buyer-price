import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Sequence

NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")
ANSWER_HEADER = ("chat_id", "target_price")


@dataclass(frozen=True, slots=True)
class Message:
    seller: bool
    text: str


@dataclass(frozen=True, slots=True)
class Dialogue:
    chat_id: str
    vertical: str
    messages: tuple[Message, ...]
    target: str | None


def read_dialogues(path: Path) -> list[Dialogue]:
    csv.field_size_limit(max(csv.field_size_limit(), 1_000_000))
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not {"chat_id", "vertical", "payload"} <= set(rows.fieldnames or ()):
            raise ValueError(f"Missing dialogue columns in {path}")
        return [
            Dialogue(
                row["chat_id"],
                row["vertical"],
                tuple(
                    Message(message["side"], message["text"])
                    for message in json.loads(row["payload"])
                ),
                row.get("target"),
            )
            for row in rows
        ]


def content_key(
    dialogue: Dialogue, *, mask_digits: bool = False
) -> tuple[tuple[bool, str], ...]:
    result = []
    for message in dialogue.messages:
        text = " ".join(message.text.lower().replace("ё", "е").split())
        if mask_digits:
            text = re.sub(r"\d+", "#", text)
        result.append((message.seller, text))
    return tuple(result)


def clean_train(train: list[Dialogue], held_out: Sequence[Dialogue]) -> list[Dialogue]:
    by_id = defaultdict(set)
    for dialogue in train:
        by_id[dialogue.chat_id].add(
            (content_key(dialogue), dialogue.vertical, dialogue.target)
        )
    held_out_keys = {content_key(dialogue) for dialogue in held_out}
    held_out_ids = {dialogue.chat_id for dialogue in held_out}

    duplicates = defaultdict(list)
    for dialogue in train:
        key = content_key(dialogue)
        if (
            key not in held_out_keys
            and dialogue.chat_id not in held_out_ids
            and len(by_id[dialogue.chat_id]) == 1
        ):
            duplicates[key].append(dialogue)
    return [
        group[0]
        for group in duplicates.values()
        if len({(dialogue.vertical, dialogue.target) for dialogue in group}) == 1
    ]


@dataclass(frozen=True, slots=True)
class Score:
    exact: int
    predicted: int
    actual: int

    @property
    def f1(self) -> float:
        return (
            2 * self.exact / (self.predicted + self.actual)
            if self.predicted + self.actual
            else 0.0
        )


def evaluate(
    dialogues: Sequence[Dialogue], predictions: Sequence[str]
) -> dict[str, Score]:
    counters = {vertical: [0, 0, 0] for vertical in VERTICALS}
    for dialogue, prediction in zip(dialogues, predictions, strict=True):
        if dialogue.target is None:
            raise ValueError("Evaluation requires a target column")
        counts = counters[dialogue.vertical]
        counts[0] += prediction != NONE and prediction == dialogue.target
        counts[1] += prediction != NONE
        counts[2] += dialogue.target != NONE
    return {vertical: Score(*counts) for vertical, counts in counters.items()}


def macro_f1(scores: dict[str, Score]) -> float:
    return sum(score.f1 for score in scores.values()) / len(VERTICALS)


def check_answer(path: Path, dialogues: Sequence[Dialogue]) -> None:
    by_id = {dialogue.chat_id: dialogue for dialogue in dialogues}
    if len(by_id) != len(dialogues):
        raise ValueError("Duplicate chat_id in the input")
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.reader(source, strict=True)
        if tuple(next(rows, ())) != ANSWER_HEADER:
            raise ValueError(f"Invalid header in {path}")
        seen = set()
        for chat_id, price in rows:
            if chat_id not in by_id or chat_id in seen:
                raise ValueError(f"Unknown or repeated chat_id {chat_id!r}")
            if price != NONE:
                if not price or price != price.strip() or price.endswith("?"):
                    raise ValueError(f"Invalid price formatting for {chat_id!r}")
                if not any(
                    price in turn.text
                    for turn in by_id[chat_id].messages
                    if not turn.seller
                ):
                    raise ValueError(
                        f"The price for {chat_id!r} is missing from the buyer's messages"
                    )
            seen.add(chat_id)
        if len(seen) != len(by_id):
            raise ValueError(f"Missing {len(by_id) - len(seen)} predictions")


def write_answer(
    path: Path, dialogues: Sequence[Dialogue], predictions: Sequence[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(ANSWER_HEADER)
            writer.writerows(
                (dialogue.chat_id, price)
                for dialogue, price in zip(dialogues, predictions, strict=True)
            )
            output.close()
            check_answer(temporary, dialogues)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
