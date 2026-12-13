"""exp02e: top-reference кросс-фичи поверх exp02d (без пересчёта текста/эмбеддингов).

Для сильных сигналов (bm25_char, idf_cov_q2t, tfidf_char_cos, emb_cos) считаем
разницу с айтемом-топ-1 по pctr и с айтемом-топ-1 по bm25_char внутри выдачи.
Плюс пара согласований рангов pctr и emb_cos.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import polars as pl

from exp02_text_features import (
    NEW_FEATURES, CACHE_TRAIN, header, elapsed, fit_eval,
)
from exp02d_embeddings import EMB_FEATURES, V5_TRAIN, V5_TEST

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
V6_TRAIN = ROOT / "data" / "exp02_train_v6.parquet"
V6_TEST = ROOT / "data" / "exp02_test_v6.parquet"

BASES = ["bm25_char", "idf_cov_q2t", "tfidf_char_cos", "emb_cos"]
TOPREF = [f"{b}_minus_top_pctr" for b in BASES] + \
         [f"{b}_minus_top_bm25" for b in BASES] + [
    "mean_pct_rank_pctr_emb", "min_pct_rank_pctr_emb",
    "min_pct_rank_pctr_bm25_char",
]


def add_topref(df: pl.DataFrame) -> pl.DataFrame:
    top_p = (df.sort(["pctr", "item_id"], descending=[True, False])
             .group_by("search_id", maintain_order=True)
             .agg([pl.col(b).first().alias(f"__{b}_tp") for b in BASES]))
    top_b = (df.sort(["bm25_char", "item_id"], descending=[True, False])
             .group_by("search_id", maintain_order=True)
             .agg([pl.col(b).first().alias(f"__{b}_tb") for b in BASES]))
    df = df.join(top_p, on="search_id", how="left").join(top_b, on="search_id", how="left")
    df = df.with_columns(
        [ (pl.col(b) - pl.col(f"__{b}_tp")).alias(f"{b}_minus_top_pctr") for b in BASES ]
        + [ (pl.col(b) - pl.col(f"__{b}_tb")).alias(f"{b}_minus_top_bm25") for b in BASES ]
        + [
            ((pl.col("pctr_pct_rank") + pl.col("emb_cos_pct_rank")) / 2.0).alias(
                "mean_pct_rank_pctr_emb"),
            pl.min_horizontal(pl.col("pctr_pct_rank"), pl.col("emb_cos_pct_rank")).alias(
                "min_pct_rank_pctr_emb"),
            pl.min_horizontal(pl.col("pctr_pct_rank"), pl.col("bm25_char_pct_rank")).alias(
                "min_pct_rank_pctr_bm25_char"),
        ]
    ).drop([f"__{b}_tp" for b in BASES] + [f"__{b}_tb" for b in BASES])
    return df


def main() -> None:
    header("1. TOP-REFERENCE ФИЧИ")
    t0 = time.perf_counter()
    tr = add_topref(pl.read_parquet(V5_TRAIN))
    te = add_topref(pl.read_parquet(V5_TEST))
    tr.write_parquet(V6_TRAIN, compression="zstd")
    te.write_parquet(V6_TEST, compression="zstd")
    print(f"добавлено {len(TOPREF)} фич; сохранено за {elapsed(t0)}")

    base = [c for c in pl.read_parquet(CACHE_TRAIN, n_rows=1).columns
            if c not in ("search_id", "item_id", "day", "target")]
    features = base + NEW_FEATURES + EMB_FEATURES + TOPREF
    tr2 = tr.filter(pl.col("day") <= 2)
    va2 = tr.filter(pl.col("day") >= 3)
    print(f"train 0..2: {tr2.height:,}; val 3..4: {va2.height:,}; фич: {len(features)}")

    header("2. CV: rank_xendcg + top-reference")
    fit_eval(tr2, va2, features, "exp02e: + top-ref")


if __name__ == "__main__":
    main()
