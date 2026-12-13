import re
from dataclasses import dataclass

HSPACE = r"[ \t\u00a0\u202f]"
LETTER = r"[^\W\d_]"
CURRENCY = r"(?:₽|[$€£₸]|руб(?:л(?:ей|ями|ях|ям|я|ь|е|и))?|[рp]|rub|rur|usd|eur|доллар(?:ов|а)?|евро|юан(?:ей|я|ь)|тенге|дирхам(?:ов|а)?|рэ)"
MILLION = (
    r"(?:мил[лль]?ион(?:ов|а|у)?|млн|мил(?:ь)?|мл|м|лям(?:ов|а|он)?|лимон(?:ов|а)?|кк)"
)
THOUSAND = r"(?:тыс(?:яч(?:ами|ах|ам|а|и|у|е|ей)?|ч)?|тыщ(?:а|и|у|е)?|тисич|тисяч|тис|тыч|тым|тсч|тыр|[кktт])"

IGNORED = re.compile(r"<[^<>\s]{1,80}>|https?://\S+|www\.\S+|\\u[\da-f]{4}", re.I)
NUMBER = re.compile(rf"(?<!\d)\d+(?:(?:[.,:]\d+)|(?:{HSPACE}+\d{{3}}(?!\d)))*")
CURRENCY_BEFORE = re.compile(rf"[₽$€£₸]{HSPACE}*$")
CURRENCY_AFTER = re.compile(rf"{HSPACE}*(?:[₽$€£₸]|{CURRENCY}(?!{LETTER}))", re.I)
SCALE_AFTER = re.compile(
    rf"{HSPACE}*(?:(?P<million>{MILLION})|(?P<thousand>{THOUSAND}))"
    rf"(?:(?!{LETTER})|(?={CURRENCY}(?!{LETTER})))",
    re.I,
)
HSPACES = re.compile(rf"{HSPACE}*")
GROUP_SEP = re.compile(rf"{HSPACE}+")
LOOSE_NUMBER = re.compile(
    rf"(?<!\d)\d+(?:{HSPACE}+[.,:]{HSPACE}*\d+|[.,:]{HSPACE}+\d+)+"
)
RATE = re.compile(
    rf"(?i)(?:{HSPACE}*/{HSPACE}*(?:мес(?:яц)?|час|сутки|кг|м[²2]?|кв)"
    rf"|{HSPACE}+(?:за куб|за квадрат|в месяц|в сутки|ежемесячный|нал|с ку|с ндс)"
    rf"|{HSPACE}*\+{HSPACE}*(?:коммуналка|сч[её]тчики))(?!{LETTER})"
)

NUMBER_WORDS = {
    "ноль": 0,
    "один": 1,
    "одна": 1,
    "одну": 1,
    "одного": 1,
    "единичку": 1,
    "два": 2,
    "две": 2,
    "двух": 2,
    "пару": 2,
    "двойку": 2,
    "полтора": 1.5,
    "полторы": 1.5,
    "три": 3,
    "трех": 3,
    "трёх": 3,
    "тройку": 3,
    "четыре": 4,
    "четырех": 4,
    "пять": 5,
    "пяти": 5,
    "пятёрку": 5,
    "пятерку": 5,
    "шесть": 6,
    "шести": 6,
    "семь": 7,
    "семи": 7,
    "восемь": 8,
    "восьми": 8,
    "девять": 9,
    "девяти": 9,
    "десять": 10,
    "десятку": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
    "пятнадцать": 15,
    "шестнадцать": 16,
    "семнадцать": 17,
    "восемнадцать": 18,
    "девятнадцать": 19,
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "пятьсят": 50,
    "полтинник": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
    "сто": 100,
    "ста": 100,
    "сотку": 100,
    "сотня": 100,
    "сотню": 100,
    "сотен": 100,
    "сотни": 100,
    "двусти": 200,
    "двести": 200,
    "двестиписят": 250,
    "триста": 300,
    "трехсот": 300,
    "трёхсот": 300,
    "четыреста": 400,
    "пятьсот": 500,
    "пятисот": 500,
    "шестьсот": 600,
    "семьсот": 700,
    "восемьсот": 800,
    "девятьсот": 900,
    "тысяча": 1_000,
    "тысячу": 1_000,
    "тысячи": 1_000,
    "тысяч": 1_000,
    "тыще": 1_000,
    "тысяче": 1_000,
    "тыщу": 1_000,
    "тыс": 1_000,
    "косарь": 1_000,
    "косаря": 1_000,
    "полмиллиона": 500_000,
    "полмиллион": 500_000,
    "полляма": 500_000,
    "миллион": 1_000_000,
    "миллиона": 1_000_000,
    "миллионов": 1_000_000,
    "милион": 1_000_000,
    "мильон": 1_000_000,
    "млн": 1_000_000,
    "лям": 1_000_000,
    "ляма": 1_000_000,
    "лямов": 1_000_000,
    "лямон": 1_000_000,
    "лимон": 1_000_000,
    "лимона": 1_000_000,
}
WORD = re.compile(rf"(?<!{LETTER})[^\W\d_]+", re.I)
HALF_PRICE = re.compile(r"\bпол[ \t\u00a0\u202f]+цены\b", re.I)


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    amount: float
    scale: int = 1
    currency: bool = False
    words: bool = False
    compound: bool = False


def mask_redacted(text: str) -> str:
    return IGNORED.sub(lambda match: " " * len(match[0]), text)


def number_value(text: str, scale: int = 1) -> float:
    compact = GROUP_SEP.sub("", text).replace(":", ".").replace(",", ".")
    parts = compact.split(".")
    if len(parts) == 1 or (scale == 1 and all(len(part) == 3 for part in parts[1:])):
        return float("".join(parts)[:18])
    return float(parts[0][:18] + "." + "".join(parts[1:])[:10])


def word_value(values: list[float]) -> float:
    if len(values) == 2 and values[0] in (100, 1_000) and 1 <= values[1] <= 9:
        return values[0] * values[1]
    if len(values) >= 2 and values[0] <= 9 and 100 <= values[1] < 1_000:
        return values[0] * 1_000 + sum(values[1:])
    total = 0
    block = 0
    last_scale = 0
    for value in values:
        if value in (1_000, 1_000_000):
            total += (block or 1) * value
            block = 0
            last_scale = value
        elif value == 100 and 1 <= block <= 9:
            block *= 100
        else:
            block += value
    return total + block * (1_000 if last_scale == 1_000_000 and block < 1_000 else 1)


def price_spans(original: str) -> list[Span]:
    """Return offsets into the unmodified turn, including plausible suffix boundaries."""
    text = mask_redacted(original)
    spans: dict[tuple[int, int], Span] = {}

    def add(span: Span) -> None:
        if (span.start, span.end) not in spans:
            spans[span.start, span.end] = span
        qualification = RATE.match(text, span.end)
        if qualification:
            rate = Span(
                span.start,
                qualification.end(),
                span.amount,
                span.scale,
                span.currency,
                span.words,
                span.compound,
            )
            spans.setdefault((rate.start, rate.end), rate)

    def add_forms(
        start: int,
        end: int,
        amount: float,
        scale: int,
        *,
        words: bool = False,
        compound: bool = False,
    ) -> None:
        prefix = CURRENCY_BEFORE.search(text, max(0, start - 8), start)
        options = [(start, end, False)]
        if prefix:
            options.append((prefix.start(), end, True))
        currency = CURRENCY_AFTER.match(text, end)
        if currency is None and text[end : end + 1] == ".":
            currency = CURRENCY_AFTER.match(text, end + 1)
        if currency:
            options.append((start, currency.end(), True))
        for left, right, marked in options:
            add(Span(left, right, amount, scale, marked, words, compound))
            if text[right : right + 1] == "." and (
                scale > 1 or currency and right == currency.end()
            ):
                add(Span(left, right + 1, amount, scale, marked, words, compound))

    def add_million_tail(
        start: int, end: int, amount: float, *, words: bool = False
    ) -> None:
        tail = NUMBER.match(text, HSPACES.match(text, end).end())
        if tail is None:
            return
        tail_value = number_value(tail[0])
        if tail_value <= 999:
            amount += tail_value * 1_000
        elif tail_value < 1_000_000:
            amount += tail_value
        else:
            return
        add_forms(start, tail.end(), amount, 1_000_000, words=words, compound=True)
        suffix = SCALE_AFTER.match(text, tail.end())
        if suffix and suffix.lastgroup == "thousand":
            add_forms(
                start, suffix.end(), amount, 1_000_000, words=words, compound=True
            )

    def add_number(start: int, end: int) -> None:
        written = text[start:end]
        add_forms(start, end, number_value(written), 1)
        suffix = SCALE_AFTER.match(text, end)
        if suffix is None and text[end : end + 1] in (".", ","):
            suffix = SCALE_AFTER.match(text, end + 1)
        if suffix:
            scale = 1_000_000 if suffix.lastgroup == "million" else 1_000
            amount = number_value(written, scale) * scale
            add_forms(start, suffix.end(), amount, scale)
            if scale == 1_000_000:
                suffix_end = suffix.end() + (
                    text[suffix.end() : suffix.end() + 1] == "."
                )
                add_million_tail(start, suffix_end, amount)

    for number in NUMBER.finditer(text):
        add_number(*number.span())
        for group in GROUP_SEP.finditer(number[0]):
            add_number(number.start() + group.end(), number.end())
    for number in LOOSE_NUMBER.finditer(text):
        add_number(*number.span())

    word_matches = list(WORD.finditer(text))
    for index, first in enumerate(word_matches):
        value = NUMBER_WORDS.get(first[0].lower())
        if value is None:
            continue
        start, end = first.span()
        values = [value]
        for following in word_matches[index + 1 : index + 6]:
            value = NUMBER_WORDS.get(following[0].lower())
            if value is None or not GROUP_SEP.fullmatch(text[end : following.start()]):
                break
            values.append(value)
            end = following.end()
        last = word_matches[index].end()
        for length in range(1, len(values) + 1):
            end = last if length == 1 else word_matches[index + length - 1].end()
            value = word_value(values[:length])
            scale = (
                1_000_000
                if 1_000_000 in values[:length]
                else (1_000 if 1_000 in values[:length] else 1)
            )
            add_forms(start, end, value, scale, words=True)
            suffix = SCALE_AFTER.match(text, end)
            if suffix and scale == 1:
                scale = 1_000_000 if suffix.lastgroup == "million" else 1_000
                add_forms(start, suffix.end(), value * scale, scale, words=True)
            elif scale == 1_000_000:
                add_million_tail(start, end, value, words=True)
    for half in HALF_PRICE.finditer(text):
        add_forms(*half.span(), 0.5, 1, words=True)
    return sorted(spans.values(), key=lambda span: (span.start, span.end))
