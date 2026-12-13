import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction import FeatureHasher

from .data import VERTICALS, Dialogue
from .spans import Span, mask_redacted, price_spans

TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+|[?%:.,…!+₽$€−–—-]")
DIGITS = re.compile(r"\d+")
CLAUSE_BREAK = re.compile(r"[!?;\n]")
RANGE_GAP = re.compile(r"\s*(?:[-−–—]|до|или)\s*", re.I)
YEAR_OR_TIME = re.compile(r"(?:19\d{2}|20\d{2}|\d{1,2}:\d{2})")
DISCOUNT_AMOUNT = re.compile(
    r"\b(?:скидк[ауие](?:\s+(?:на|в размере|размером|около))?"
    r"|(?:скин(?:ьте|ете|уть)|сниз(?:ьте|ите|ить)|сброс(?:ьте|ите|ить)|уступ(?:ите|ить))\s+на)"
    r"\s*(?:[:—-]\s*)?$"
)

CUES = {
    "buy": r"\b(?:забер\w*|забрат\w*|возьм\w*|взять|купл\w*|купит\w*|покуп\w*|оформ\w*|беру|брать|сним\w*|снять|аренд\w*)\b",
    "pay": r"\b(?:запла\w*|оплач\w*|оплат\w*|плат\w*|да(?:м|дим)|накину|предлага\w*)\b",
    "budget": r"\b(?:бюджет\w*|максим\w*|макс|предел\w*|потол\w*|располага\w*|рассчитыва\w*|рассматрив\w*|потян\w*|готов\w*|всего|на руках|на кармане|в наличии|могу|можем|есть только|у меня)\b",
    "bargain": r"\b(?:торг\w*|договор\w*|уступ\w*|отда\w*|отдад\w*|соглас\w*|обсуд\w*|закро\w*|подвин\w*|устро\w*|подойд\w*|возможно|реально|вариант\w*|пойдет|забира\w*|интерес\w*)\b",
    "discount": r"\b(?:скид\w*|скин\w*|сброс\w*|сниж\w*|сниз\w*|дешевле|спуст\w*|минус|убав\w*)\b",
    "delivery": r"\b(?:достав\w*|пересыл\w*|отправ\w*|сдэк\w*|почт\w*|перевоз\w*|привез\w*)\b",
    "exchange": r"\b(?:допла\w*|обмен\w*|поменя\w*|меняе\w*|меняю|взамен|ключ в ключ)\b",
    "listing": r"\b(?:в объявлении|на сайте|по прайсу|у вас|стоит|стоят|цен[ауы]|стоимост\w*|ценник\w*|в описании|у других|нашел|рынок|на авито)\b",
    "payment_part": r"\b(?:залог\w*|аванс\w*|предоплат\w*|брон\w*|материал\w*|комисси\w*|счетчик\w*|коммун\w*|первоначаль\w*|взнос\w*|ипотек\w*|креди\w*)\b",
    "quantity": r"\b(?:размер\w*|квадрат\w*|куб\w*|метр\w*|сантим\w*|килограмм\w*|грамм\w*|километр\w*|соток|площадь|этаж\w*|штук\w*|пробег\w*|мм|см|км|кг|м²|кв|мл|дюйм\w*|цилиндр\w*)\b",
    "time": r"\b(?:час\w*|минут\w*|утр\w*|вечер\w*|сегодня|завтра|послезавтра|дней|день|недел\w*|год\w*|лет|месяц\w*|сут\w*|рано|поздно|подъед\w*|врем\w*|числа)\b",
    "refuse": r"\b(?:дорого|дороговато|нет|не устро\w*|не интерес\w*|не готов\w*|не могу|не вариант|не возьм\w*|не потян\w*|выше|перебор\w*)\b",
    "agree": r"\b(?:договорились|давайте|соглас\w*|хорошо|подходит|устраивает|сойдет|идет|ок|вполне|отлично|нормально)\b",
    "ask": r"\b(?:сколько|почем|какая цена|куда|когда|во сколько|уточн\w*|какой|каких|зачем)\b",
}
CUES = {name: re.compile(pattern) for name, pattern in CUES.items()}


@dataclass(frozen=True, slots=True)
class Turn:
    dialogue: int
    tokens: tuple[str, ...]
    previous_seller: tuple[str, ...]
    next_seller: tuple[str, ...]
    previous_buyer: tuple[str, ...]
    vertical: str
    positive: bool


@dataclass(frozen=True, slots=True)
class Candidate:
    text: str
    turn: int
    left: tuple[str, ...]
    right: tuple[str, ...]
    before: str
    after: str
    span_shape: str


@dataclass(slots=True)
class Prepared:
    dialogues: list[Dialogue]
    offsets: np.ndarray
    candidate_dialogue: np.ndarray
    turn_dialogue: np.ndarray
    turn_lookup: np.ndarray
    anchor_lookup: np.ndarray
    anchor_representative: np.ndarray
    text: tuple[str, ...]
    dense: np.ndarray
    columns: tuple[str, ...]
    local: csr_matrix
    intent: csr_matrix
    conversation: csr_matrix
    labels: np.ndarray
    turn_labels: np.ndarray
    anchor_labels: np.ndarray
    dialogue_labels: np.ndarray
    rule_scores: np.ndarray
    discount_amount: np.ndarray

    @property
    def sizes(self) -> np.ndarray:
        return np.diff(self.offsets)


def normalized(text: str) -> str:
    return text.lower().replace("ё", "е")


def tokenize(text: str) -> tuple[str, ...]:
    return tuple(
        "n" if word[0].isdigit() else word for word in TOKEN.findall(normalized(text))
    )


def ngrams(words: tuple[str, ...], sizes: Iterable[int], prefix: str) -> Iterable[str]:
    for size in sizes:
        for index in range(len(words) - size + 1):
            yield prefix + " ".join(words[index : index + size])


def local_tokens(candidate: Candidate, turn: Turn) -> Iterable[str]:
    left, right = candidate.left, candidate.right
    for side, tokens in (("l", left), ("r", right)):
        yield from ngrams(tokens, (1, 2), side)
    arrow = " <price> "
    window = left[-6:] + ("<price>",) + right[:6]
    yield from ngrams(window, (2, 3, 4), "w")
    joined = candidate.before + arrow + candidate.after
    for size in (3, 4, 5):
        for index in range(len(joined) - size + 1):
            yield f"c{joined[index : index + size]}"

    for distance in range(1, 4):
        near_left = left[-distance] if len(left) >= distance else "<start>"
        near_right = right[distance - 1] if len(right) >= distance else "<end>"
        for side, token in (("l", near_left), ("r", near_right)):
            yield f"{side}{distance}={token}"
            yield f"{side}{distance}={token[:4]}"
        if distance == 1:
            yield f"adjacent={near_left}|{near_right}"
            yield f"shape-left={candidate.span_shape}|{near_left}"
            yield f"shape-right={candidate.span_shape}|{near_right}"

    yield f"shape={candidate.span_shape}"
    yield f"category={turn.vertical}"
    yield f"{turn.vertical}={candidate.span_shape}"
    yield from ngrams(turn.previous_seller[-12:], (1, 2), "p")
    yield from ngrams(turn.next_seller[:12], (1, 2), "s")


def intent_tokens(turn: Turn) -> Iterable[str]:
    yield f"category={turn.vertical}"
    for prefix, words in (
        ("buyer", turn.tokens[:36] + turn.tokens[36:][-12:]),
        ("seller_before", turn.previous_seller[-18:]),
        ("seller_after", turn.next_seller[:18]),
        ("buyer_before", turn.previous_buyer[-18:]),
    ):
        yield from ngrams(words, (1, 2, 3), prefix)
        for word in words:
            for size in (3, 4):
                if len(word) > size:
                    yield f"{prefix}stem={word[:size]}"
                    yield f"{prefix}end={word[-size:]}"
        for cue_name, cue in CUES.items():
            if cue.search(" ".join(words)):
                yield f"{prefix}:{cue_name}"
                yield f"{turn.vertical}:{prefix}:{cue_name}"
    shape = " ".join(turn.tokens[:8])
    yield f"begin={shape}"


def conversation_tokens(
    dialogue: Dialogue,
    tokens: list[tuple[str, ...]],
) -> Iterable[str]:
    yield f"category={dialogue.vertical}"
    selected = list(range(min(18, len(tokens)))) + list(
        range(max(18, len(tokens) - 8), len(tokens))
    )
    first_buyer = True
    for index in selected:
        role = "seller" if dialogue.messages[index].seller else "buyer"
        words = tokens[index][:22] + tokens[index][22:][-10:]
        yield from ngrams(words, (1, 2), role)
        joined = " ".join(words)
        for name, pattern in CUES.items():
            if pattern.search(joined):
                yield f"{role}:{name}"
                yield f"{dialogue.vertical}:{role}:{name}"
        if role == "buyer" and first_buyer:
            yield from ngrams(words, (1, 2, 3), "first_buyer")
            first_buyer = False


def group_anchor(text: str, span: Span) -> int:
    if text[span.start] in "₽$€£₸":
        return span.end - len(
            text[span.start : span.end].lstrip("₽$€£₸ \t\u00a0\u202f")
        )
    return span.start


def best_anchors(text: str, spans: list[Span]) -> dict[int, Span]:
    by_start: dict[int, Span] = {}
    for span in spans:
        key = group_anchor(text, span)
        existing = by_start.get(key)
        value = (span.compound, span.scale, span.currency, span.end)
        if existing is None or value > (
            existing.compound,
            existing.scale,
            existing.currency,
            existing.end,
        ):
            by_start[key] = span
    return by_start


def side_neighbors(
    roles: list[bool], seller: bool
) -> tuple[list[int | None], list[int | None]]:
    before, after = [None] * len(roles), [None] * len(roles)
    last = None
    for index, role in enumerate(roles):
        before[index] = last
        if role == seller:
            last = index
    last = None
    for index in range(len(roles) - 1, -1, -1):
        after[index] = last
        if roles[index] == seller:
            last = index
    return before, after


def pattern_features(
    row: dict[str, float],
    left: str,
    right: str,
    previous_seller: str,
    next_seller: str,
) -> None:
    near_left = CLAUSE_BREAK.split(left[-80:])[-1]
    near_right = CLAUSE_BREAK.split(right[:80])[0]
    for name, pattern in CUES.items():
        lmatch = list(pattern.finditer(near_left))
        rmatch = pattern.search(near_right)
        row[f"left_{name}"] = len(near_left) - lmatch[-1].end() if lmatch else 99
        row[f"right_{name}"] = rmatch.start() if rmatch else 99
        row[f"buyer_{name}"] = bool(
            pattern.search(left[-160:]) or pattern.search(right[:160])
        )
        row[f"reply_{name}"] = bool(pattern.search(next_seller[:180]))
        row[f"seller_{name}"] = bool(pattern.search(previous_seller[-180:]))


def distances(
    row: dict[str, float], key: str, amount: float, other: list[float]
) -> None:
    scale_log = math.log(1_000)
    value = math.log(max(amount, 0.001))
    ratios = [math.log(price) - value for price in other if price > 0]
    closest = min(ratios, key=abs, default=20)
    row[f"{key}_near"] = closest
    row[f"{key}_scaled"] = min(
        (abs(ratio - scale_log * round(ratio / scale_log)) for ratio in ratios),
        default=20,
    )
    row[f"{key}_larger"] = sum(ratio > 0.001 for ratio in ratios)
    row[f"{key}_smaller"] = sum(ratio < -0.001 for ratio in ratios)
    row[f"{key}_equal"] = sum(abs(ratio) <= 0.001 for ratio in ratios)


def rules(row: dict[str, float]) -> float:
    result = -1.9
    result += 0.55 * row["currency"] + 0.75 * row["has_scale"]
    result += (
        0.9 * row["prefix_for"] + 0.8 * row["prefix_upto"] + 0.85 * row["range_right"]
    )
    result += 1.0 * (min(row["left_buy"], row["right_buy"]) < 25)
    result += 1.0 * (min(row["left_budget"], row["right_budget"]) < 25)
    result += 0.8 * (min(row["left_pay"], row["right_pay"]) < 20)
    result += 1.0 * (min(row["left_bargain"], row["right_bargain"]) < 20)
    result += 0.65 * row["isolated"] + 0.6 * row["reply_refuse"]
    result -= 1.5 * (row["right_quantity"] < 5 or row["time_shape"] or row["percent"])
    result -= 1.3 * (
        min(row["left_delivery"], row["left_exchange"], row["left_discount"]) < 10
    )
    result -= 0.9 * (row["left_refuse"] < 8 or row["range_left"])
    result += 0.25 * row["widest"]
    result += min(row["log_amount"], 18) * 0.015
    return result


def prepare(dialogues: list[Dialogue]) -> Prepared:
    turns: list[Turn] = []
    candidates: list[Candidate] = []
    rows: list[dict[str, float]] = []
    labels: list[bool] = []
    discount_amounts: list[bool] = []
    anchor_lookup: list[int] = []
    representative: list[int] = []
    conversation = []
    offsets = [0]
    candidate_dialogue = []
    for dialogue_index, dialogue in enumerate(dialogues):
        messages = dialogue.messages
        spans = [price_spans(message.text) for message in messages]
        anchors = [
            best_anchors(message.text, possible)
            for message, possible in zip(messages, spans, strict=True)
        ]
        roles = [message.seller for message in messages]
        earlier_seller, later_seller = side_neighbors(roles, True)
        earlier_buyer, _ = side_neighbors(roles, False)
        texts = [mask_redacted(message.text) for message in messages]
        tokenized = [tokenize(text) for text in texts]
        conversation.append(tokenized)
        all_buyers = [
            (i, anchor.amount)
            for i, group in enumerate(anchors)
            if not roles[i]
            for anchor in group.values()
        ]
        all_sellers = [
            (i, anchor.amount)
            for i, group in enumerate(anchors)
            if roles[i]
            for anchor in group.values()
        ]
        repetitions = Counter(amount for _, amount in all_buyers)
        for index, (message, possible, group) in enumerate(
            zip(messages, spans, anchors, strict=True)
        ):
            if message.seller or not possible:
                continue
            previous, following, previous_buyer = (
                earlier_seller[index],
                later_seller[index],
                earlier_buyer[index],
            )
            prior = normalized(texts[previous]) if previous is not None else ""
            reply = normalized(texts[following]) if following is not None else ""
            turn_texts = [message.text[span.start : span.end] for span in possible]
            turns.append(
                Turn(
                    dialogue_index,
                    tokenized[index],
                    tokenized[previous] if previous is not None else (),
                    tokenized[following] if following is not None else (),
                    tokenized[previous_buyer] if previous_buyer is not None else (),
                    dialogue.vertical,
                    dialogue.target in turn_texts,
                )
            )
            possible_keys = sorted(group)
            key_order = {key: order for order, key in enumerate(possible_keys)}
            first_anchor = len(representative)
            representative.extend([-1] * len(possible_keys))
            counts = Counter(group_anchor(message.text, span) for span in possible)
            before_prices = [
                amount for position, amount in all_buyers if position < index
            ]
            after_prices = [
                amount for position, amount in all_buyers if position > index
            ]
            previous_offer = [
                amount for position, amount in all_sellers if position < index
            ]
            next_offer = [
                amount for position, amount in all_sellers if position > index
            ]
            for span, price in zip(possible, turn_texts, strict=True):
                left = normalized(texts[index][: span.start])
                right = normalized(texts[index][span.end :])
                discount_amounts.append(bool(DISCOUNT_AMOUNT.search(left[-72:])))
                before = DIGITS.sub("0", " ".join(left[-36:].split()))[-28:]
                after = DIGITS.sub("0", " ".join(right[:36].split()))[:28]
                shape = DIGITS.sub(
                    lambda match: "0" * min(len(match[0]), 6), normalized(price)
                )
                candidates.append(
                    Candidate(
                        price,
                        len(turns) - 1,
                        tokenize(left[-120:])[-12:],
                        tokenize(right[:120])[:12],
                        before,
                        after,
                        shape,
                    )
                )
                labels.append(price == dialogue.target)
                candidate_dialogue.append(dialogue_index)
                anchor_key = group_anchor(message.text, span)
                anchor = group[anchor_key]
                order = key_order[anchor_key]
                anchor_lookup.append(first_anchor + order)
                if span == anchor:
                    representative[first_anchor + order] = len(candidates) - 1
                anchor_before = group[possible_keys[order - 1]] if order else None
                anchor_after = (
                    group[possible_keys[order + 1]]
                    if order + 1 < len(possible_keys)
                    else None
                )
                left_gap = (
                    message.text[anchor_before.end : span.start]
                    if anchor_before and anchor_before.end <= span.start
                    else ""
                )
                right_gap = (
                    message.text[anchor.end : anchor_after.start]
                    if anchor_after and anchor.end <= anchor_after.start
                    else ""
                )
                digits = sum(char.isdigit() for char in price)
                row = {
                    **{
                        f"category_{v.lower()}": dialogue.vertical == v
                        for v in VERTICALS
                    },
                    "log_amount": math.log1p(span.amount),
                    "log_anchor": math.log1p(anchor.amount),
                    "log_scale": math.log10(span.scale),
                    "has_scale": span.scale > 1,
                    "currency": span.currency,
                    "compound": span.compound,
                    "word_number": span.words,
                    "amount_digits": digits,
                    "has_decimal": bool(re.search(r"\d[.,]\d", price)),
                    "symbol_currency": any(sign in price for sign in "₽$€£₸"),
                    "ascii_space": " " in price,
                    "nonbreaking_space": "\xa0" in price or "\u202f" in price,
                    "text_length": len(price),
                    "text_ends_with_period": price.endswith("."),
                    "text_starts_with_currency": price[0] in "₽$€£₸",
                    "ends_with_letter": price[-1].isalpha(),
                    "order_in_turn": order,
                    "remaining_anchors": len(group) - order - 1,
                    "variants": counts[anchor_key],
                    "widest": span.end == anchor.end,
                    "boundary_gap": anchor.end - span.end,
                    "round_5": span.amount > 0 and span.amount % 5 == 0,
                    "round_50": span.amount > 0 and span.amount % 50 == 0,
                    "round_1000": span.amount > 0 and span.amount % 1_000 == 0,
                    "repeat_value": repetitions[anchor.amount] - 1,
                    "time_shape": bool(YEAR_OR_TIME.fullmatch(price)),
                    "percent": right.lstrip().startswith("%"),
                    "range_left": bool(RANGE_GAP.fullmatch(right_gap)),
                    "range_right": bool(RANGE_GAP.fullmatch(left_gap)),
                    "left_gap": span.start,
                    "right_gap": len(right),
                    "turn_size": len(message.text),
                    "relative_start": span.start / max(1, len(message.text)),
                    "dialogue_length": len(messages),
                    "position": index,
                    "position_from_end": len(messages) - index - 1,
                    "buyer_anchors": len(all_buyers),
                    "seller_anchors": len(all_sellers),
                    "previous_seller": previous is not None,
                    "next_seller": following is not None,
                    "previous_buyer": previous_buyer is not None,
                    "seller_distance": index - previous if previous is not None else -1,
                    "reply_distance": following - index
                    if following is not None
                    else -1,
                    "prefix_for": bool(re.search(r"\b(?:за|по|на)\s*$", left)),
                    "prefix_upto": bool(
                        re.search(r"\b(?:до|не больше|не дороже|максимум)\s*$", left)
                    ),
                    "prefix_from": bool(re.search(r"\bот\s*$", left)),
                    "prefix_of": bool(re.search(r"\b(?:в|к|с|от)\s*$", left)),
                    "starts_clause": not left
                    or left.rstrip().endswith((".", "!", "?", ":", "—", "\n")),
                    "question": "?" in right[:24],
                    "punctuation_right": bool(
                        right and right.lstrip()[:1] in ("?", ".", ",", "!", ")", "…")
                    ),
                    "attached_right": bool(
                        right and not right[0].isspace() and right[0].isalnum()
                    ),
                    "attached_left": bool(
                        left and not left[-1].isspace() and left[-1].isalnum()
                    ),
                    "isolated": len(tokenized[index]) <= 3,
                    "rate": bool(
                        re.match(
                            r"\s*(?:/|в час|в месяц|за (?:штук|кг|метр|куб|единиц|работ))",
                            right,
                        )
                    ),
                }
                pattern_features(row, left, right, prior, reply)
                distances(row, "buyer_before", anchor.amount, before_prices)
                distances(row, "buyer_after", anchor.amount, after_prices)
                distances(row, "seller_before", anchor.amount, previous_offer)
                distances(row, "seller_after", anchor.amount, next_offer)
                distances(
                    row,
                    "same_turn",
                    anchor.amount,
                    [other.amount for k, other in group.items() if k != anchor_key],
                )
                rows.append(row)
        offsets.append(len(candidates))

    hasher = FeatureHasher(n_features=2**18, input_type="string", dtype=np.float32)
    local = (
        hasher.transform(
            local_tokens(candidate, turns[candidate.turn]) for candidate in candidates
        )
        if candidates
        else csr_matrix((0, hasher.n_features), dtype=np.float32)
    )
    intent = (
        hasher.transform(intent_tokens(turn) for turn in turns)
        if turns
        else csr_matrix((0, hasher.n_features), dtype=np.float32)
    )
    conversation_features = (
        hasher.transform(
            conversation_tokens(dialogue, tokenized)
            for dialogue, tokenized in zip(dialogues, conversation, strict=True)
        )
        if conversation
        else csr_matrix((0, hasher.n_features), dtype=np.float32)
    )
    anchor_labels = np.zeros(len(representative), dtype=np.uint8)
    np.maximum.at(anchor_labels, np.asarray(anchor_lookup, dtype=np.intp), labels)
    dialogue_labels = np.zeros(len(dialogues), dtype=np.uint8)
    np.maximum.at(
        dialogue_labels, np.asarray(candidate_dialogue, dtype=np.intp), labels
    )
    return Prepared(
        dialogues,
        np.asarray(offsets),
        np.asarray(candidate_dialogue, dtype=np.intp),
        np.asarray([turn.dialogue for turn in turns], dtype=np.intp),
        np.asarray([candidate.turn for candidate in candidates], dtype=np.intp),
        np.asarray(anchor_lookup, dtype=np.intp),
        np.asarray(representative, dtype=np.intp),
        tuple(candidate.text for candidate in candidates),
        np.asarray([list(row.values()) for row in rows], dtype=np.float32)
        if rows
        else np.empty((0, 0), dtype=np.float32),
        tuple(rows[0]) if rows else (),
        local,
        intent,
        conversation_features,
        np.asarray(labels, dtype=np.uint8),
        np.asarray([turn.positive for turn in turns], dtype=np.uint8),
        anchor_labels,
        dialogue_labels,
        np.asarray([rules(row) for row in rows], dtype=np.float32),
        np.asarray(discount_amounts, dtype=bool),
    )
