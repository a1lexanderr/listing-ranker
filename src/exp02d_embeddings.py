"""exp02d: семантические эмбеддинги (model2vec) поверх exp02.

Статические мультиязычные эмбеддинги (potion-multilingual-128M), косинус
query-title + within-search relative + кросс с pctr. Дёшево на CPU.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from model2vec import StaticModel

from exp02_text_features import (
    NEW_FEATURES, CACHE_TRAIN, OUT_TRAIN, OUT_TEST,
    fit_eval, header, elapsed, norm_expr,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "train.parquet"
TEST = ROOT / "data" / "test.parquet"
V5_TRAIN = ROOT / "data" / "exp02_train_v5.parquet"
V5_TEST = ROOT / "data" / "exp02_test_v5.parquet"
MODEL = "minishlab/potion-multilingual-128M"

EMB_BASE = ["emb_cos"]
EMB_FEATURES = EMB_BASE + [
    f"emb_cos_{s}" for s in ("rank", "pct_rank", "z", "minus_mean", "max_gap")
] + ["pctr_pct_rank_x_emb_cos_pct_rank"]


def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype(np.float32)


def add_rel(df: pl.DataFrame) -> pl.DataFrame:
    base = "emb_cos"
    return df.with_columns(
        pl.col(base).rank("dense", descending=True).over("search_id").alias("__r"),
        pl.col(base).mean().over("search_id").alias("__m"),
        pl.col(base).std().over("search_id").alias("__s"),
        pl.col(base).max().over("search_id").alias("__mx"),
        pl.len().over("search_id").alias("__n"),
    ).with_columns(
        pl.when(pl.col("__n") > 1)
        .then((pl.col("__n") - pl.col("__r")) / (pl.col("__n") - 1))
        .otherwise(1.0).alias("emb_cos_pct_rank"),
        (pl.col(base) - pl.col("__m")).alias("emb_cos_minus_mean"),
        pl.when(pl.col("__s") > 1e-9)
        .then((pl.col(base) - pl.col("__m")) / pl.col("__s"))
        .otherwise(0.0).alias("emb_cos_z"),
        (pl.col("__mx") - pl.col(base)).alias("emb_cos_max_gap"),
    ).rename({"__r": "emb_cos_rank"}).drop(["__m", "__s", "__mx", "__n"])


def main(no_eval: bool = False) -> None:
    header("1. ЭМБЕДДИНГИ")
    t0 = time.perf_counter()
    raw_tr = pl.read_parquet(TRAIN, columns=["search_id", "item_id", "query", "title"])
    raw_te = pl.read_parquet(TEST, columns=["search_id", "item_id", "query", "title"])
    raw_tr = raw_tr.with_columns(norm_expr("query").alias("q"), norm_expr("title").alias("t"))
    raw_te = raw_te.with_columns(norm_expr("query").alias("q"), norm_expr("title").alias("t"))

    all_t = pl.concat([raw_tr["t"], raw_te["t"]]).unique().sort()
    all_q = pl.concat([raw_tr["q"], raw_te["q"]]).unique().sort()
    all_t_list = all_t.to_list()
    all_q_list = all_q.to_list()
    tmap = all_t.to_frame("t").with_row_index("t_idx")
    qmap = all_q.to_frame("q").with_row_index("q_idx")
    raw_tr = raw_tr.join(tmap, on="t", how="left").join(qmap, on="q", how="left")
    raw_te = raw_te.join(tmap, on="t", how="left").join(qmap, on="q", how="left")
    print(f"уникальных заголовков: {len(all_t_list):,}; запросов: {len(all_q_list):,}")

    model = StaticModel.from_pretrained(MODEL)
    t1 = time.perf_counter()
    T = l2norm(model.encode(all_t_list))
    Q = l2norm(model.encode(all_q_list))
    print(f"encode: {elapsed(t1)}; dim={T.shape[1]}")

    def cos_rows(df: pl.DataFrame, chunk: int = 200_000) -> np.ndarray:
        ti = df["t_idx"].to_numpy()
        qi = df["q_idx"].to_numpy()
        out = np.empty(df.height, dtype=np.float32)
        for s in range(0, df.height, chunk):
            e = min(s + chunk, df.height)
            out[s:e] = np.einsum("ij,ij->i", Q[qi[s:e]], T[ti[s:e]])
        return out

    t1 = time.perf_counter()
    raw_tr = raw_tr.with_columns(pl.Series("emb_cos", cos_rows(raw_tr)))
    raw_te = raw_te.with_columns(pl.Series("emb_cos", cos_rows(raw_te)))
    print(f"cosine по строкам: {elapsed(t1)}")
    del T, Q, model
    gc.collect()

    keys = ["search_id", "item_id"]
    tr = pl.read_parquet(OUT_TRAIN)
    te = pl.read_parquet(OUT_TEST)
    assert raw_tr.select(keys).equals(tr.select(keys))
    assert raw_te.select(keys).equals(te.select(keys))
    tr = pl.concat([tr, raw_tr.select(EMB_BASE)], how="horizontal")
    te = pl.concat([te, raw_te.select(EMB_BASE)], how="horizontal")
    tr = add_rel(tr)
    te = add_rel(te)
    tr = tr.with_columns(
        (pl.col("pctr_pct_rank") * pl.col("emb_cos_pct_rank")).alias(
            "pctr_pct_rank_x_emb_cos_pct_rank"))
    te = te.with_columns(
        (pl.col("pctr_pct_rank") * pl.col("emb_cos_pct_rank")).alias(
            "pctr_pct_rank_x_emb_cos_pct_rank"))
    tr.write_parquet(V5_TRAIN, compression="zstd")
    te.write_parquet(V5_TEST, compression="zstd")
    print(f"добавлено {len(EMB_FEATURES)} фич; сохранено за {elapsed(t0)}")
    if no_eval:
        return

    base = [c for c in pl.read_parquet(CACHE_TRAIN, n_rows=1).columns
            if c not in ("search_id", "item_id", "day", "target")]
    features = base + NEW_FEATURES + EMB_FEATURES
    tr2 = tr.filter(pl.col("day") <= 2)
    va2 = tr.filter(pl.col("day") >= 3)
    print(f"train 0..2: {tr2.height:,}; val 3..4: {va2.height:,}; фич: {len(features)}")

    header("2. CV: rank_xendcg + embeddings")
    fit_eval(tr2, va2, features, "exp02d: + emb_cos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-eval", action="store_true",
                        help="только собрать v5-кэш, без CV")
    main(no_eval=parser.parse_args().no_eval)
