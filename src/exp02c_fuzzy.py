"""exp02c: fuzzy-лексические фичи (rapidfuzz) поверх exp02.

Ловят опечатки, перестановки и частичные совпадения слов, дополняя char-BM25.
Считаем на уникальных парах (query, title), затем раскладываем по строкам.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process
from rapidfuzz.distance import LCSseq

from exp02_text_features import (
    NEW_FEATURES, CACHE_TRAIN, OUT_TRAIN, OUT_TEST,
    fit_eval, header, elapsed, norm_expr,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "train.parquet"
TEST = ROOT / "data" / "test.parquet"
V4_TRAIN = ROOT / "data" / "exp02_train_v4.parquet"
V4_TEST = ROOT / "data" / "exp02_test_v4.parquet"

SCORERS = {
    "fuzz_ratio": fuzz.ratio,
    "fuzz_partial_ratio": fuzz.partial_ratio,
    "fuzz_token_set": fuzz.token_set_ratio,
    "fuzz_token_sort": fuzz.token_sort_ratio,
    "fuzz_partial_token_set": fuzz.partial_token_set_ratio,
    "fuzz_partial_token_sort": fuzz.partial_token_sort_ratio,
    "lcs_sim": LCSseq.normalized_similarity,
}
FUZZ_BASE = list(SCORERS)
REL_BASE = ["fuzz_token_set", "fuzz_token_sort", "fuzz_partial_ratio", "lcs_sim"]
CROSS = ["pctr_pct_rank_x_fuzz_token_set_pct_rank",
         "pctr_pct_rank_x_lcs_pct_rank"]
FUZZ_FEATURES = (FUZZ_BASE
                 + [f"{b}_{s}" for b in REL_BASE
                    for s in ("rank", "pct_rank", "z", "minus_mean", "max_gap")]
                 + CROSS)


def add_rel(df: pl.DataFrame) -> pl.DataFrame:
    for base in REL_BASE:
        rank, mean, std, mx = (f"__{base}_rank", f"__{base}_mean",
                               f"__{base}_std", f"__{base}_max")
        df = df.with_columns(
            pl.col(base).rank("dense", descending=True).over("search_id").alias(rank),
            pl.col(base).mean().over("search_id").alias(mean),
            pl.col(base).std().over("search_id").alias(std),
            pl.col(base).max().over("search_id").alias(mx),
            pl.len().over("search_id").alias("__size"),
        ).with_columns(
            pl.when(pl.col("__size") > 1)
            .then((pl.col("__size") - pl.col(rank)) / (pl.col("__size") - 1))
            .otherwise(1.0).alias(f"{base}_pct_rank"),
            (pl.col(base) - pl.col(mean)).alias(f"{base}_minus_mean"),
            pl.when(pl.col(std) > 1e-9)
            .then((pl.col(base) - pl.col(mean)) / pl.col(std))
            .otherwise(0.0).alias(f"{base}_z"),
            (pl.col(mx) - pl.col(base)).alias(f"{base}_max_gap"),
        ).rename({rank: f"{base}_rank"}).drop([mean, std, mx, "__size"])
    return df


def main() -> None:
    header("1. FUZZY ФИЧИ")
    t0 = time.perf_counter()
    raw_tr = pl.read_parquet(TRAIN, columns=["search_id", "item_id", "query", "title"])
    raw_te = pl.read_parquet(TEST, columns=["search_id", "item_id", "query", "title"])
    raw_tr = raw_tr.with_columns(norm_expr("query").alias("q"), norm_expr("title").alias("t"))
    raw_te = raw_te.with_columns(norm_expr("query").alias("q"), norm_expr("title").alias("t"))

    pairs = pl.concat([raw_tr.select(["q", "t"]), raw_te.select(["q", "t"])]).unique()
    print(f"уникальных пар: {pairs.height:,}")
    qs = pairs["q"].to_list()
    ts = pairs["t"].to_list()
    for name, scorer in SCORERS.items():
        t1 = time.perf_counter()
        vals = process.cpdist(qs, ts, scorer=scorer, workers=-1)
        pairs = pairs.with_columns(pl.Series(name, np.asarray(vals, dtype=np.float32) / 100.0))
        print(f"  {name:<26} {elapsed(t1)}")

    keys = ["search_id", "item_id"]
    tr = pl.read_parquet(OUT_TRAIN)
    te = pl.read_parquet(OUT_TEST)
    raw_tr = raw_tr.with_row_index("__i").join(pairs, on=["q", "t"], how="left").sort("__i").drop("__i")
    raw_te = raw_te.with_row_index("__i").join(pairs, on=["q", "t"], how="left").sort("__i").drop("__i")
    assert raw_tr.select(keys).equals(tr.select(keys))
    assert raw_te.select(keys).equals(te.select(keys))
    tr = pl.concat([tr, raw_tr.select(FUZZ_BASE)], how="horizontal")
    te = pl.concat([te, raw_te.select(FUZZ_BASE)], how="horizontal")
    tr = add_rel(tr)
    te = add_rel(te)
    tr = tr.with_columns(
        (pl.col("pctr_pct_rank") * pl.col("fuzz_token_set_pct_rank")).alias(CROSS[0]),
        (pl.col("pctr_pct_rank") * pl.col("lcs_sim_pct_rank")).alias(CROSS[1]),
    )
    te = te.with_columns(
        (pl.col("pctr_pct_rank") * pl.col("fuzz_token_set_pct_rank")).alias(CROSS[0]),
        (pl.col("pctr_pct_rank") * pl.col("lcs_sim_pct_rank")).alias(CROSS[1]),
    )
    tr.write_parquet(V4_TRAIN, compression="zstd")
    te.write_parquet(V4_TEST, compression="zstd")
    print(f"добавлено {len(FUZZ_FEATURES)} фич; сохранено за {elapsed(t0)}")

    base = [c for c in pl.read_parquet(CACHE_TRAIN, n_rows=1).columns
            if c not in ("search_id", "item_id", "day", "target")]
    features = base + NEW_FEATURES + FUZZ_FEATURES
    tr2 = tr.filter(pl.col("day") <= 2)
    va2 = tr.filter(pl.col("day") >= 3)
    print(f"train 0..2: {tr2.height:,}; val 3..4: {va2.height:,}; фич: {len(features)}")

    from sklearn.metrics import roc_auc_score
    vp = va2.filter(pl.col("target").sum().over("search_id") > 0)
    y = (vp["target"] > 0).cast(pl.Int8).to_numpy()
    print("\nAUC fuzzy (val, target>0):")
    for c in FUZZ_BASE + ["bm25_char", "pctr"]:
        x = vp[c].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
        print(f"  {c:<26} {roc_auc_score(y, x):.4f}")

    header("2. CV: rank_xendcg + fuzzy")
    fit_eval(tr2, va2, features, "exp02c: + fuzzy")


if __name__ == "__main__":
    main()
