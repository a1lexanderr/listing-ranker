"""Быстрые smoke-тесты для метрики NDCG@10 и упаковщика сабмита."""
from __future__ import annotations

import base64
import math
import sys
import unittest
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (str(ROOT), str(SRC)):
    if path not in sys.path:
        sys.path.insert(0, path)

import pack_submission  # noqa: E402
from metrics import ndcg_at_10, ndcg_details  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_linear_gain_and_cutoff_10(self) -> None:
        # 12 позиций в одной выдаче: item на 11-й позиции имеет target=3,
        # он входит в IDCG@10, но не попадает в top-10 предсказания.
        items = [f"item_{i:02d}" for i in range(12)]
        targets = [1, 0, 3, 0, 0, 0, 0, 0, 0, 0, 3, 0]
        scores = [12 - i for i in range(12)]
        df = pl.DataFrame(
            {
                "search_id": ["s1"] * 12,
                "item_id": items,
                "target": targets,
                "score": scores,
            }
        )

        # Предсказанный top-10: target=1 на pos=1, target=3 на pos=3.
        dcg = 1.0 / math.log2(1 + 1) + 3.0 / math.log2(3 + 1)
        # Идеальный top-10: target=3 на pos=1, target=3 на pos=2, target=1 на pos=3.
        idcg = (
            3.0 / math.log2(1 + 1)
            + 3.0 / math.log2(2 + 1)
            + 1.0 / math.log2(3 + 1)
        )
        self.assertAlmostEqual(ndcg_at_10(df), dcg / idcg, places=12)

    def test_skips_zero_target_searches(self) -> None:
        df = pl.DataFrame(
            {
                "search_id": ["pos", "pos", "zero", "zero"],
                "item_id": ["a", "b", "c", "d"],
                "target": [0, 3, 0, 0],
                "score": [2.0, 1.0, 5.0, 4.0],
            }
        )
        det = ndcg_details(df)
        self.assertEqual(det["search_id"].to_list(), ["pos"])
        expected = (3.0 / math.log2(3)) / (3.0 / math.log2(2))
        self.assertAlmostEqual(ndcg_at_10(df), expected, places=12)

        only_zero = df.filter(pl.col("search_id") == "zero")
        self.assertEqual(ndcg_details(only_zero).height, 0)
        self.assertTrue(math.isnan(ndcg_at_10(only_zero)))

    def test_tie_break_lexicographic_item_id(self) -> None:
        # Лексикографически "10" < "2"; при равном score "10" должен стоять выше.
        df = pl.DataFrame(
            {
                "search_id": ["s1", "s1", "s2", "s2"],
                "item_id": ["2", "10", "10", "2"],
                "target": [3, 0, 3, 0],
                "score": [1.0, 1.0, 1.0, 1.0],
            }
        )
        # В s1: pos1="10"(0), pos2="2"(3) -> 1/log2(3). В s2: pos1="10"(3) -> 1.0.
        expected = ((1.0 / math.log2(3)) + 1.0) / 2.0
        self.assertAlmostEqual(ndcg_at_10(df), expected, places=12)


class TestPackSubmission(unittest.TestCase):
    def test_top10_sort_and_zlib_base64_roundtrip(self) -> None:
        # s1: 15 объявлений, проверяем обрезку до 10 и лексикографический tie-break ("02" < "10")
        s1_items = [f"item_{i:02d}" for i in range(15)]
        s1_scores = [float(i) for i in range(15)]
        # Сделаем ничью между item_02 и item_10 на максимальном скоре 100.0
        s1_scores[2] = 100.0
        s1_scores[10] = 100.0

        # s2: 4 объявления (< 10)
        s2_items = ["b", "a", "d", "c"]
        s2_scores = [1.0, 1.0, 5.0, 3.0]

        keys = pd.DataFrame(
            {
                "search_id": ["s1"] * 15 + ["s2"] * 4,
                "item_id": s1_items + s2_items,
            }
        )
        # Перемешиваем порядок строк в predictions, чтобы проверить align_predictions
        preds = (
            pd.DataFrame(
                {
                    "search_id": ["s1"] * 15 + ["s2"] * 4,
                    "item_id": s1_items + s2_items,
                    "score": s1_scores + s2_scores,
                }
            )
            .iloc[::-1]
            .reset_index(drop=True)
        )

        aligned = pack_submission.align_predictions(keys, preds)
        packed = pack_submission.pack_submission(aligned)

        lines = packed.strip().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0], pack_submission.HEADER)
        self.assertEqual(
            lines[1],
            pack_submission.test_fingerprint(keys.sort_values(["search_id", "item_id"])),
        )

        raw = zlib.decompress(base64.b64decode(lines[2]))
        indices = np.frombuffer(raw, dtype=np.dtype("u1"))
        # 10 из s1 + 4 из s2
        self.assertEqual(len(indices), 14)

        s1_sorted = sorted(s1_items)
        s2_sorted = sorted(s2_items)
        s1_top10 = [s1_sorted[i] for i in indices[:10]]
        s2_top = [s2_sorted[i] for i in indices[10:]]

        # Ожидаемый top-10 для s1: сперва item_02, затем item_10 (при равном 100.0),
        # далее по убыванию скора: 14, 13, 12, 11, 9, 8, 7, 6.
        self.assertEqual(
            s1_top10,
            [
                "item_02",
                "item_10",
                "item_14",
                "item_13",
                "item_12",
                "item_11",
                "item_09",
                "item_08",
                "item_07",
                "item_06",
            ],
        )
        # Для s2: d(5.0), c(3.0), a(1.0), b(1.0)
        self.assertEqual(s2_top, ["d", "c", "a", "b"])

    def test_align_predictions_validation_errors(self) -> None:
        keys = pd.DataFrame({"search_id": ["s1", "s1"], "item_id": ["a", "b"]})

        # Дубликат пары
        dup = pd.DataFrame(
            {"search_id": ["s1", "s1"], "item_id": ["a", "a"], "score": [1.0, 2.0]}
        )
        with self.assertRaises(ValueError):
            pack_submission.align_predictions(keys, dup)

        # NaN / inf / -inf
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            bad = pd.DataFrame(
                {"search_id": ["s1", "s1"], "item_id": ["a", "b"], "score": [1.0, bad_val]}
            )
            with self.assertRaises(ValueError):
                pack_submission.align_predictions(keys, bad)

        # Несовпадение набора пар при равном числе строк
        mismatch = pd.DataFrame(
            {"search_id": ["s1", "s1"], "item_id": ["a", "c"], "score": [1.0, 2.0]}
        )
        with self.assertRaises(ValueError):
            pack_submission.align_predictions(keys, mismatch)

        # Неверные колонки
        wrong_cols = pd.DataFrame(
            {"search_id": ["s1", "s1"], "item_id": ["a", "b"], "pred": [1.0, 2.0]}
        )
        with self.assertRaises(ValueError):
            pack_submission.align_predictions(keys, wrong_cols)


if __name__ == "__main__":
    unittest.main()
