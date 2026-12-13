"""exp02b: rank-fusion кросс-фичи поверх exp02 (без пересчёта текста).

Идея: топ-фичей стал pctr_pct_rank * bm25_pct_rank. Добавляем больше
согласований рангов pctr и текстовых скоров (RRF, min/mean, произведения),
чтобы модель лучше выбирала top-1.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import polars as pl

from exp02_text_features import (
    NEW_FEATURES, CACHE_TRAIN, OUT_TRAIN, OUT_TEST, SEED,
    fit_eval, header, elapsed,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
V3_TRAIN = ROOT / "data" / "exp02_train_v3.parquet"
V3_TEST = ROOT / "data" / "exp02_test_v3.parquet"

CROSS2 = [
    "pctr_pct_rank_x_bm25_char_pct_rank",
    "pctr_pct_rank_x_idf_cov_q2t_pct_rank",
    "pctr_pct_rank_x_word_coverage_pct_rank",
    "pctr_pct_rank_x_tfidf_char_cos_pct_rank",
    "min_pct_rank_pctr_bm25_char",
    "mean_pct_rank_pctr_bm25_char",
    "rrf_pctr_bm25_word",
    "rrf_pctr_bm25_char",
    "rrf_pctr_tfidf_char",
    "pctr_rank_plus_bm25_char_rank",
]


def add_cross2(df: pl.DataFrame) -> pl.DataFrame:
    a = pl.col("pctr_pct_rank")
    return df.with_columns(
        (a * pl.col("bm25_char_pct_rank")).alias("pctr_pct_rank_x_bm25_char_pct_rank"),
        (a * pl.col("idf_cov_q2t_pct_rank")).alias("pctr_pct_rank_x_idf_cov_q2t_pct_rank"),
        (a * pl.col("word_coverage_pct_rank")).alias("pctr_pct_rank_x_word_coverage_pct_rank"),
        (a * pl.col("tfidf_char_cos_pct_rank")).alias("pctr_pct_rank_x_tfidf_char_cos_pct_rank"),
        pl.min_horizontal(a, pl.col("bm25_char_pct_rank")).alias("min_pct_rank_pctr_bm25_char"),
        ((a + pl.col("bm25_char_pct_rank")) / 2.0).alias("mean_pct_rank_pctr_bm25_char"),
        (1.0 / (60.0 + pl.col("pctr_rank")) + 1.0 / (60.0 + pl.col("bm25_word_rank"))).alias(
            "rrf_pctr_bm25_word"),
        (1.0 / (60.0 + pl.col("pctr_rank")) + 1.0 / (60.0 + pl.col("bm25_char_rank"))).alias(
            "rrf_pctr_bm25_char"),
        (1.0 / (60.0 + pl.col("pctr_rank")) + 1.0 / (60.0 + pl.col("tfidf_char_cos_rank"))).alias(
            "rrf_pctr_tfidf_char"),
        (pl.col("pctr_rank") + pl.col("bm25_char_rank")).alias("pctr_rank_plus_bm25_char_rank"),
    )


def main() -> None:
    header("1. RANK-FUSION ФИЧИ")
    t0 = time.perf_counter()
    tr = pl.read_parquet(OUT_TRAIN)
    te = pl.read_parquet(OUT_TEST)
    tr = add_cross2(tr)
    te = add_cross2(te)
    tr.write_parquet(V3_TRAIN, compression="zstd")
    te.write_parquet(V3_TEST, compression="zstd")
    print(f"добавлено {len(CROSS2)} фич; сохранено за {elapsed(t0)}")
    print(f"  {V3_TRAIN.name} ({V3_TRAIN.stat().st_size / 1e6:.0f} MB)")

    base = [c for c in pl.read_parquet(CACHE_TRAIN, n_rows=1).columns
            if c not in ("search_id", "item_id", "day", "target")]
    features = base + NEW_FEATURES + CROSS2
    tr2 = tr.filter(pl.col("day") <= 2)
    va2 = tr.filter(pl.col("day") >= 3)
    print(f"train 0..2: {tr2.height:,}; val 3..4: {va2.height:,}; фич: {len(features)}")

    header("2. CV: rank_xendcg + rank-fusion")
    model, _ = fit_eval(tr2, va2, features, "exp02b: + rank fusion")


if __name__ == "__main__":
    main()
