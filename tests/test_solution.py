import tempfile
import unittest
from pathlib import Path

import numpy as np

from price_extraction.data import (
    NONE,
    Dialogue,
    Message,
    check_answer,
    clean_train,
    evaluate,
    write_answer,
)
from price_extraction.features import prepare
from price_extraction.models import gate_input, propose
from price_extraction.spans import price_spans


def parts(text):
    return {text[span.start : span.end]: span for span in price_spans(text)}


class ExtractionTests(unittest.TestCase):
    def test_preserves_surface_form_and_ignores_placeholders(self):
        text = "<PHONE-#12> За 17,5К? Ещё могу 17\xa0500 ₽."
        found = parts(text)
        self.assertNotIn("12", found)
        self.assertIn("17,5К", found)
        self.assertNotIn("17,5К?", found)
        self.assertEqual(found["17,5К"].amount, 17_500)
        self.assertEqual(found["17\xa0500 ₽"].amount, 17_500)

    def test_compound_prices_and_range_endpoints(self):
        found = parts("Готов на 1 млн 250 тыс. Диапазон от 14 до 16 тыс.")
        self.assertEqual(found["1 млн 250 тыс"].amount, 1_250_000)
        self.assertEqual(found["16 тыс"].amount, 16_000)
        self.assertEqual(
            parts("триста пять тысяч")["триста пять тысяч"].amount, 305_000
        )

    def test_only_buyer_turns_generate_candidates(self):
        dialogue = Dialogue(
            "0007",
            "Goods",
            (Message(False, "Добрый день"), Message(True, "800 ₽")),
            NONE,
        )
        prepared = prepare([dialogue])
        self.assertEqual(prepared.text, ())
        self.assertEqual(propose(prepared, np.empty(0)).text, (NONE,))


class OutputTests(unittest.TestCase):
    def test_metric_counts_inexact_price_as_both_misses(self):
        data = [
            Dialogue("1", "Goods", (), "12,5к"),
            Dialogue("2", "Goods", (), "12 500"),
            Dialogue("3", "Goods", (), NONE),
            Dialogue("4", "Goods", (), NONE),
        ]
        score = evaluate(data, ["12,5к", "12500", "300", NONE])["Goods"]
        self.assertEqual((score.exact, score.predicted, score.actual), (1, 3, 2))
        self.assertEqual(score.f1, 0.4)

    def test_csv_preserves_id_and_quotes_decimal_comma(self):
        dialogue = Dialogue(
            "0007",
            "Goods",
            (Message(False, "Могу за 12,5к"), Message(True, "14000")),
            None,
        )
        with tempfile.TemporaryDirectory() as workdir:
            path = Path(workdir) / "answer.csv"
            write_answer(path, [dialogue], ["12,5к"])
            self.assertEqual(
                path.read_text(encoding="utf-8"), 'chat_id,target_price\n0007,"12,5к"\n'
            )
            with self.assertRaises(ValueError):
                write_answer(path, [dialogue], ["14000"])
            check_answer(path, [dialogue])

    def test_clean_train_omits_held_out_and_conflicting_labels(self):
        first = Dialogue("1", "Goods", (Message(False, "За 500"),), "500")
        same = Dialogue("2", "Goods", (Message(False, "За 500"),), "500")
        conflict = Dialogue("3", "Goods", (Message(False, "За 500"),), NONE)
        unrelated = Dialogue("4", "Services", (Message(False, "До 2000"),), "2000")
        self.assertEqual(clean_train([first, same, unrelated], []), [first, unrelated])
        self.assertEqual(clean_train([first, conflict, unrelated], []), [unrelated])
        self.assertEqual(clean_train([first, unrelated], [same]), [unrelated])


class DecisionTests(unittest.TestCase):
    def test_explicit_discount_is_excluded_without_losing_the_offer(self):
        dialogue = Dialogue(
            "1",
            "Goods",
            (Message(False, "Сделаете скидку 1000 рублей? За 5000 ₽ заберу."),),
            "5000 ₽",
        )
        data = prepare([dialogue])
        score = np.asarray(
            [{"1000 рублей": 3, "5000 ₽": 1}.get(text, -6) for text in data.text]
        )
        raw = {name: score for name in ("stacked", "listwise", "blend", "lexical")}
        proposed, _ = gate_input(data, raw, use_rules=True)
        self.assertEqual(proposed.text, ("5000 ₽",))

    def test_higher_of_two_plausible_explicit_offers(self):
        dialogue = Dialogue(
            "2",
            "Transport",
            (
                Message(False, "Предлагаю 130 тыс"),
                Message(True, "Маловато"),
                Message(False, "У меня на руках 110 тысяч"),
            ),
            "130 тыс",
        )
        data = prepare([dialogue])
        score = np.asarray(
            [{"130 тыс": 0.4, "110 тысяч": 0.9}.get(text, -6) for text in data.text]
        )
        raw = {name: score for name in ("stacked", "listwise", "blend", "lexical")}
        proposed, _ = gate_input(data, raw, use_rules=True)
        self.assertEqual(proposed.text, ("130 тыс",))
