"""exp01: улучшенные табличные + быстрые текстовые фичи.

Валидация: train = дни 0..2, val = дни 3..4.
Модели: LGBMClassifier (multiclass, early stopping по NDCG@10),
LGBMRanker (lambdarank / rank_xendcg) и бленд по внутривыдачевым рангам.
Лучший вариант обучается на днях 0..4 и обновляет submission.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer

from metrics import ndcg_at_10, ndcg_details

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
warnings.filterwarnings("ignore", message=".*eval_at.*")

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "train.parquet"
TEST = ROOT / "data" / "test.parquet"
CACHE_TRAIN = ROOT / "data" / "exp01_train_v1.parquet"
CACHE_TEST = ROOT / "data" / "exp01_test_v1.parquet"
SUBMISSION = ROOT / "submission.csv"
PACKED = ROOT / "submission-top10.txt"
SEED = 42
OLD_BEST = 0.270018

BASE_NUM = [
    "pctr", "price", "item_age_days", "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
]
FEATURES = BASE_NUM + [
    "logcat_hours_centered",
    # pctr внутри выдачи
    "search_size", "pctr_logit", "pctr_rank", "pctr_pct_rank",
    "pctr_minus_mean", "pctr_minus_median", "pctr_over_max",
    "pctr_max_gap", "pctr_z",
    # price внутри выдачи
    "price_log", "price_rank", "price_pct_rank", "price_over_median",
    "log_price_minus_median", "price_is_zero",
    # age внутри выдачи
    "age_log", "age_rank", "age_minus_min",
    # история пользователя по объявлению
    "item_viewed", "item_views_log", "pctr_x_item_views",
    # локация без сырого id
    "loc_freq", "price_vs_loc_median",
    # текст
    "q_len_chars", "t_len_chars", "q_len_words", "t_len_words",
    "len_words_ratio", "len_chars_ratio", "query_in_title",
    "word_coverage", "jaccard", "num_coverage",
    "tfidf_char_cos", "tfidf_word_cos",
    # категория
    "category_code",
]
TEXT_FEATURES = {
    "q_len_chars", "t_len_chars", "q_len_words", "t_len_words",
    "len_words_ratio", "len_chars_ratio", "query_in_title",
    "word_coverage", "jaccard", "num_coverage",
    "tfidf_char_cos", "tfidf_word_cos",
}
SCALAR_FEATURES = [f for f in FEATURES if f not in {"tfidf_char_cos", "tfidf_word_cos"}]
CAT_FEATURES = ["category_code"]


def header(title: str) -> None:
    print(f"\n{'=' * 92}\n{title}\n{'=' * 92}")


def elapsed(t0: float) -> str:
    return f"{time.perf_counter() - t0:.1f} c"


def norm_expr(col: str) -> pl.Expr:
    return (
        pl.col(col)
        .fill_null("")
        .str.to_lowercase()
        .str.replace_all("ё", "е")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )


def location_stats() -> tuple[dict[int, float], dict[int, float], float]:
    stats = (
        pl.scan_parquet(TRAIN)
        .group_by("location_id")
        .agg(pl.len().alias("n"), pl.col("price").median().alias("med"))
        .collect(engine="streaming")
    )
    global_median = float(
        pl.scan_parquet(TRAIN).select(pl.col("price").median()).collect().item()
    )
    total_rows = int(stats["n"].sum())
    # Доля строк train, а не абсолютное количество: масштаб не зависит от размера выборки.
    freq = {
        int(r["location_id"]): float(r["n"] / total_rows)
        for r in stats.iter_rows(named=True)
    }
    median = {int(r["location_id"]): float(r["med"]) for r in stats.iter_rows(named=True)}
    return freq, median, global_median


def category_codes() -> dict[int, int]:
    values = (
        pl.concat(
            [
                pl.read_parquet(TRAIN, columns=["category"]),
                pl.read_parquet(TEST, columns=["category"]),
            ]
        )["category"]
        .unique()
        .sort()
        .to_list()
    )
    return {int(v): i for i, v in enumerate(values)}


def build_scalar_features(
    path: Path,
    loc_stats: tuple[dict[int, float], dict[int, float], float],
    cat_map: dict[int, int],
) -> pl.DataFrame:
    freq_map, median_map, global_median = loc_stats
    lf = pl.scan_parquet(path)
    has_target = "target" in lf.collect_schema()
    cols = (
        ["search_id", "item_id", "day", "query", "title"]
        + BASE_NUM
        + ["user_logcat_hours_since_view", "category", "location_id"]
    )
    if has_target:
        cols.append("target")

    df = (
        lf.select(cols)
        .with_columns(
            norm_expr("query").alias("q_norm"),
            norm_expr("title").alias("t_norm"),
        )
        .with_columns(
            pl.col("q_norm").str.extract_all(r"[\p{L}\p{N}]+").alias("_q_tok"),
            pl.col("t_norm").str.extract_all(r"[\p{L}\p{N}]+").alias("_t_tok"),
        )
        .with_columns(
            pl.col("_q_tok").list.unique().alias("_q_uniq"),
            pl.col("_t_tok").list.unique().alias("_t_uniq"),
            pl.col("_q_tok")
            .list.eval(pl.element().filter(pl.element().str.contains(r"\d")))
            .alias("_q_num"),
        )
        .with_columns(
            pl.len().over("search_id").alias("search_size"),
            pl.col("pctr").mean().over("search_id").alias("_pctr_mean"),
            pl.col("pctr").median().over("search_id").alias("_pctr_med"),
            pl.col("pctr").max().over("search_id").alias("_pctr_max"),
            pl.col("pctr").std().over("search_id").alias("_pctr_std"),
            pl.col("price").median().over("search_id").alias("_price_med"),
            pl.col("item_age_days").min().over("search_id").alias("_age_min"),
            pl.col("user_logcat_hours_since_view").median().over("day").alias("_day_hours_med"),
        )
        .with_columns(
            pl.col("pctr").rank("dense", descending=True).over("search_id").alias("pctr_rank"),
            pl.col("price").rank("dense", descending=True).over("search_id").alias("price_rank"),
            pl.col("item_age_days").rank("dense").over("search_id").alias("age_rank"),
            pl.col("_q_uniq").list.len().alias("_q_uniq_n"),
            pl.col("_t_uniq").list.len().alias("_t_uniq_n"),
            pl.col("_q_uniq").list.set_intersection(pl.col("_t_uniq")).alias("_inter"),
            pl.col("_q_num").list.len().alias("_q_num_n"),
        )
        .with_columns(
            pl.col("_inter").list.len().alias("_inter_n"),
            pl.col("_q_num").list.set_intersection(pl.col("_t_uniq")).list.len().alias("_num_hit"),
        )
        .with_columns(
            # pctr
            (pl.col("pctr").clip(1e-6, 1 - 1e-6) / (1 - pl.col("pctr").clip(1e-6, 1 - 1e-6))).log().alias("pctr_logit"),
            pl.when(pl.col("search_size") > 1)
            .then((pl.col("search_size") - pl.col("pctr_rank")) / (pl.col("search_size") - 1))
            .otherwise(1.0)
            .alias("pctr_pct_rank"),
            (pl.col("pctr") - pl.col("_pctr_mean")).alias("pctr_minus_mean"),
            (pl.col("pctr") - pl.col("_pctr_med")).alias("pctr_minus_median"),
            (pl.col("pctr") / (pl.col("_pctr_max") + 1e-6)).alias("pctr_over_max"),
            (pl.col("_pctr_max") - pl.col("pctr")).alias("pctr_max_gap"),
            pl.when(pl.col("_pctr_std") > 1e-9)
            .then((pl.col("pctr") - pl.col("_pctr_mean")) / pl.col("_pctr_std"))
            .otherwise(0.0)
            .alias("pctr_z"),
            # price
            pl.col("price").log1p().alias("price_log"),
            pl.when(pl.col("search_size") > 1)
            .then((pl.col("search_size") - pl.col("price_rank")) / (pl.col("search_size") - 1))
            .otherwise(1.0)
            .alias("price_pct_rank"),
            (pl.col("price") / (pl.col("_price_med") + 1.0)).alias("price_over_median"),
            (pl.col("price").log1p() - pl.col("_price_med").log1p()).alias("log_price_minus_median"),
            (pl.col("price") == 0).cast(pl.Int8).alias("price_is_zero"),
            # age
            pl.col("item_age_days").log1p().alias("age_log"),
            (pl.col("item_age_days") - pl.col("_age_min")).alias("age_minus_min"),
            # история по объявлению
            (pl.col("user_item_views_7d") > 0).cast(pl.Int8).alias("item_viewed"),
            pl.col("user_item_views_7d").log1p().alias("item_views_log"),
            (pl.col("pctr") * (1 + pl.col("user_item_views_7d"))).alias("pctr_x_item_views"),
            # локация / день
            pl.col("location_id")
            .replace_strict(freq_map, default=0.0, return_dtype=pl.Float64)
            .alias("loc_freq"),
            (
                pl.col("price")
                / (
                    pl.col("location_id")
                    .replace_strict(median_map, default=global_median, return_dtype=pl.Float64)
                    + 1.0
                )
            ).alias("price_vs_loc_median"),
            (pl.col("user_logcat_hours_since_view") - pl.col("_day_hours_med")).alias("logcat_hours_centered"),
            pl.col("category")
            .replace_strict(cat_map, return_dtype=pl.Int32)
            .alias("category_code"),
            # текст: длины
            pl.col("q_norm").str.len_chars().alias("q_len_chars"),
            pl.col("t_norm").str.len_chars().alias("t_len_chars"),
            pl.col("_q_tok").list.len().alias("q_len_words"),
            pl.col("_t_tok").list.len().alias("t_len_words"),
            pl.when(pl.col("_t_tok").list.len() > 0)
            .then(pl.col("_q_tok").list.len() / pl.col("_t_tok").list.len())
            .otherwise(None)
            .alias("len_words_ratio"),
            pl.when(pl.col("_q_uniq_n") > 0)
            .then(pl.col("_inter_n") / pl.col("_q_uniq_n"))
            .otherwise(0.0)
            .alias("word_coverage"),
            pl.when(pl.col("_q_uniq_n") + pl.col("_t_uniq_n") - pl.col("_inter_n") > 0)
            .then(pl.col("_inter_n") / (pl.col("_q_uniq_n") + pl.col("_t_uniq_n") - pl.col("_inter_n")))
            .otherwise(0.0)
            .alias("jaccard"),
            pl.when(pl.col("_q_num_n") > 0)
            .then(pl.col("_num_hit") / pl.col("_q_num_n"))
            .otherwise(None)
            .alias("num_coverage"),
        )
        .with_columns(
            pl.when(pl.col("t_len_chars") > 0)
            .then(pl.col("q_len_chars") / pl.col("t_len_chars"))
            .otherwise(None)
            .alias("len_chars_ratio"),
            pl.when(pl.col("q_len_chars") > 0)
            .then(pl.col("t_norm").str.contains(pl.col("q_norm"), literal=True))
            .otherwise(False)
            .cast(pl.Int8)
            .alias("query_in_title"),
        )
        .select(
            ["search_id", "item_id", "day"] + SCALAR_FEATURES + ["q_norm", "t_norm"]
            + (["target"] if has_target else [])
        )
        .collect(engine="streaming")
    )
    if not has_target:
        df = df.with_columns(pl.lit(None, dtype=pl.Int8).alias("target"))
    return df


def fit_vectorizers(train: pl.DataFrame) -> dict[str, TfidfVectorizer]:
    queries = train["q_norm"].unique().to_list()
    titles = train["t_norm"].unique()
    if titles.len() > 150_000:
        titles = titles.sample(n=150_000, seed=SEED)
    corpus = queries + titles.to_list()
    print(f"  TF-IDF корпус: {len(corpus):,} текстов")
    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=100_000,
        sublinear_tf=True, dtype=np.float32,
    )
    word_vec = TfidfVectorizer(
        analyzer="word", token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2),
        min_df=3, max_features=100_000, sublinear_tf=True, dtype=np.float32,
    )
    t0 = time.perf_counter()
    char_vec.fit(corpus)
    print(f"  char_wb 3..5: vocab={len(char_vec.vocabulary_):,} ({elapsed(t0)})")
    t0 = time.perf_counter()
    word_vec.fit(corpus)
    print(f"  word 1..2: vocab={len(word_vec.vocabulary_):,} ({elapsed(t0)})")
    return {"char": char_vec, "word": word_vec}


def add_tfidf(df: pl.DataFrame, vecs: dict[str, TfidfVectorizer], chunk: int = 150_000) -> pl.DataFrame:
    n = df.height
    char_cos = np.empty(n, dtype=np.float32)
    word_cos = np.empty(n, dtype=np.float32)
    q_col = df["q_norm"]
    t_col = df["t_norm"]
    t0 = time.perf_counter()
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        qs = q_col.slice(start, stop - start).to_list()
        ts = t_col.slice(start, stop - start).to_list()
        qc = vecs["char"].transform(qs)
        tc = vecs["char"].transform(ts)
        char_cos[start:stop] = np.asarray(qc.multiply(tc).sum(axis=1)).ravel()
        qw = vecs["word"].transform(qs)
        tw = vecs["word"].transform(ts)
        word_cos[start:stop] = np.asarray(qw.multiply(tw).sum(axis=1)).ravel()
        if start == 0 or stop == n or (start // chunk) % 5 == 0:
            print(f"    tfidf {stop:,}/{n:,} ({elapsed(t0)})")
    return df.with_columns(
        pl.Series("tfidf_char_cos", char_cos),
        pl.Series("tfidf_word_cos", word_cos),
    ).drop(["q_norm", "t_norm"])


def build_or_load(rebuild: bool) -> tuple[pl.DataFrame, pl.DataFrame]:
    header("1. ФИЧИ")
    if (
        not rebuild
        and CACHE_TRAIN.exists()
        and CACHE_TEST.exists()
        and CACHE_TRAIN.stat().st_mtime >= TRAIN.stat().st_mtime
        and CACHE_TEST.stat().st_mtime >= TEST.stat().st_mtime
    ):
        train = pl.read_parquet(CACHE_TRAIN)
        test = pl.read_parquet(CACHE_TEST)
        print(f"загружен кэш: train={train.height:,}, test={test.height:,}, фич={len(FEATURES)}")
        return train, test

    t0 = time.perf_counter()
    loc_stats = location_stats()
    cat_map = category_codes()
    train = build_scalar_features(TRAIN, loc_stats, cat_map)
    test = build_scalar_features(TEST, loc_stats, cat_map)
    print(f"табличные + текстовые скалярные фичи: {elapsed(t0)}; "
          f"train={train.height:,}, test={test.height:,}")

    t0 = time.perf_counter()
    vecs = fit_vectorizers(train)
    train = add_tfidf(train, vecs)
    test = add_tfidf(test, vecs)
    print(f"TF-IDF cosine: {elapsed(t0)}")

    train.write_parquet(CACHE_TRAIN, compression="zstd")
    test.write_parquet(CACHE_TEST, compression="zstd")
    print(f"кэш: {CACHE_TRAIN.name} ({CACHE_TRAIN.stat().st_size / 1e6:.0f} MB), "
          f"{CACHE_TEST.name} ({CACHE_TEST.stat().st_size / 1e6:.0f} MB)")
    return train, test


def to_pandas(df: pl.DataFrame) -> pd.DataFrame:
    pdf = df.select(FEATURES).to_pandas()
    for col in FEATURES:
        pdf[col] = pdf[col].astype("int32" if col in CAT_FEATURES else "float32")
    return pdf


def positive_grouped(df: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray]:
    df = df.filter(pl.col("target").sum().over("search_id") > 0).sort("search_id")
    groups = (
        df.group_by("search_id", maintain_order=True)
        .agg(pl.len().alias("n"))["n"]
        .to_numpy()
        .astype(np.int32)
    )
    return df, groups


def map_labels(df: pl.DataFrame) -> np.ndarray:
    y = df["target"].to_numpy()
    return np.where(y == 3, 2, y).astype(np.int32)


def rank_pct(df: pl.DataFrame, scores: np.ndarray) -> np.ndarray:
    tmp = df.select("search_id").with_columns(pl.Series("score", np.asarray(scores, dtype=np.float64)))
    return (
        tmp.with_columns(
            (pl.col("score").rank("average").over("search_id") / pl.len().over("search_id")).alias("rp")
        )["rp"]
        .to_numpy()
    )


def metric_context(df: pl.DataFrame):
    """df уже отсортирован по search_id и содержит только позитивные выдачи."""
    search = df["search_id"].to_numpy()
    change = np.r_[True, search[1:] != search[:-1]]
    group_idx = np.cumsum(change) - 1
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], len(search)]
    target = df["target"].to_numpy().astype(np.float64)
    item_ids = df["item_id"].to_numpy()
    unique_items = np.unique(item_ids)
    item_rank = np.searchsorted(unique_items, item_ids)
    log_den = np.log2(np.arange(1, 11) + 1)
    idcg = np.zeros(len(starts), dtype=np.float64)
    for g in range(len(starts)):
        top = np.sort(target[starts[g]:ends[g]])[::-1][:10]
        idcg[g] = (top / log_den[: len(top)]).sum()
    return group_idx, starts, target, item_rank, idcg


def make_feval(context) -> callable:
    group_idx, starts, target, item_rank, idcg = context
    n = len(target)
    groups = len(starts)
    arange = np.arange(n)

    def feval(_y_true, y_pred):
        scores = y_pred[:, 1] + 3.0 * y_pred[:, 2]
        order = np.lexsort((item_rank, -scores, group_idx))
        g_sorted = group_idx[order]
        pos = arange - starts[g_sorted]
        mask = pos < 10
        contrib = target[order][mask] / np.log2(pos[mask] + 2.0)
        dcg = np.bincount(g_sorted[mask], weights=contrib, minlength=groups)
        return "ndcg@10", float((dcg / idcg).mean()), True

    return feval


def evaluate(frame: pl.DataFrame, scores: np.ndarray, name: str) -> list[tuple]:
    tmp = frame.with_columns(pl.Series("score", np.asarray(scores, dtype=np.float64)))
    rows = []
    for label, part in [("all", tmp)] + [
        (f"day={d}", tmp.filter(pl.col("day") == d)) for d in (3, 4)
    ]:
        details = ndcg_details(part)
        value = float(details["ndcg"].mean()) if details.height else float("nan")
        rows.append((name, label, value, details.height))
    return rows


def print_eval(rows: list[tuple]) -> None:
    print(f"\n{'model':<18} {'split':<8} {'ndcg@10':>10} {'searches':>10}")
    for name, split, value, n in rows:
        print(f"{name:<18} {split:<8} {value:>10.6f} {n:>10,}")


def print_importance(model, name: str, top: int = 20) -> None:
    importance = model.booster_.feature_importance(importance_type="gain")
    names = model.booster_.feature_name()
    total = importance.sum()
    order = np.argsort(importance)[::-1][:top]
    text_share = sum(
        importance[i] for i, n in enumerate(names) if n in TEXT_FEATURES
    ) / total
    print(f"\nтоп-{top} фич ({name}, gain); текст = {text_share:.1%} всего gain:")
    for rank, idx in enumerate(order, 1):
        print(f"  {rank:>2}. {names[idx]:<34} {importance[idx] / total:>7.2%}")


def fit_classifier(
    train: pl.DataFrame,
    va_metric: pl.DataFrame,
    context,
    n_estimators: int,
    patience: int,
) -> tuple[lgb.LGBMClassifier, int, float, np.ndarray]:
    x_tr = to_pandas(train)
    y_tr = map_labels(train)
    x_va = to_pandas(va_metric)
    y_va = map_labels(va_metric)
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        max_bin=127,
        n_jobs=-1,
        random_state=SEED,
        verbose=-1,
    )
    t0 = time.perf_counter()
    model.fit(
        x_tr,
        y_tr,
        eval_set=[(x_va, y_va)],
        eval_metric=make_feval(context),
        categorical_feature=CAT_FEATURES,
        callbacks=[
            lgb.early_stopping(patience, first_metric_only=True, verbose=False),
            lgb.log_evaluation(0),
        ],
    )
    best = int(model.best_iteration_ or n_estimators)
    proba = model.predict_proba(x_va)
    scores = 1.0 * proba[:, 1] + 3.0 * proba[:, 2]
    return model, best, time.perf_counter() - t0, scores


def fit_ranker(
    train: pl.DataFrame,
    va_metric: pl.DataFrame,
    objective: str,
    n_estimators: int,
    patience: int,
) -> tuple[lgb.LGBMRanker, int, float, np.ndarray]:
    tr_pos, g_tr = positive_grouped(train)
    x_tr = to_pandas(tr_pos)
    y_tr = tr_pos["target"].to_numpy().astype(np.int32)
    _, g_va = positive_grouped(va_metric)
    x_va = to_pandas(va_metric)
    y_va = va_metric["target"].to_numpy().astype(np.int32)
    model = lgb.LGBMRanker(
        objective=objective,
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        max_bin=127,
        label_gain=[0, 1, 2, 3],
        lambdarank_truncation_level=10,
        metric="ndcg",
        eval_at=[10],
        n_jobs=-1,
        random_state=SEED,
        verbose=-1,
    )
    t0 = time.perf_counter()
    model.fit(
        x_tr,
        y_tr,
        group=g_tr,
        eval_set=[(x_va, y_va)],
        eval_group=[g_va],
        categorical_feature=CAT_FEATURES,
        callbacks=[
            lgb.early_stopping(patience, first_metric_only=True, verbose=False),
            lgb.log_evaluation(0),
        ],
    )
    best = int(model.best_iteration_ or n_estimators)
    scores = model.predict(x_va)
    return model, best, time.perf_counter() - t0, scores


def train_final_classifier(train: pl.DataFrame, n_estimators: int) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=3, n_estimators=n_estimators,
        learning_rate=0.05, num_leaves=31, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, max_bin=127,
        n_jobs=-1, random_state=SEED, verbose=-1,
    )
    model.fit(to_pandas(train), map_labels(train), categorical_feature=CAT_FEATURES)
    return model


def train_final_ranker(train: pl.DataFrame, objective: str, n_estimators: int) -> lgb.LGBMRanker:
    tr_pos, groups = positive_grouped(train)
    model = lgb.LGBMRanker(
        objective=objective, n_estimators=n_estimators, learning_rate=0.05,
        num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, max_bin=127, label_gain=[0, 1, 2, 3],
        lambdarank_truncation_level=10, metric="ndcg", eval_at=[10],
        n_jobs=-1, random_state=SEED, verbose=-1,
    )
    model.fit(
        to_pandas(tr_pos), tr_pos["target"].to_numpy().astype(np.int32),
        group=groups, categorical_feature=CAT_FEATURES,
    )
    return model


def classifier_test_scores(model: lgb.LGBMClassifier, test: pl.DataFrame) -> np.ndarray:
    proba = model.predict_proba(to_pandas(test))
    return 1.0 * proba[:, 1] + 3.0 * proba[:, 2]


def make_submission(test: pl.DataFrame, scores: np.ndarray) -> None:
    header("6. SUBMISSION")
    test_keys = test.select(["search_id", "item_id"])
    sub = pl.DataFrame(
        {
            "search_id": test_keys["search_id"],
            "item_id": test_keys["item_id"],
            "score": np.asarray(scores, dtype=np.float64),
        }
    )
    sample = pl.read_csv(ROOT / "sample_submission.csv", columns=["search_id", "item_id"])
    assert sub.height == sample.height == 979_632
    assert not sub.select(["search_id", "item_id"]).is_duplicated().any()
    assert np.isfinite(scores).all()
    if not sub.select(["search_id", "item_id"]).sort(["search_id", "item_id"]).equals(
        sample.sort(["search_id", "item_id"])
    ):
        raise ValueError("набор пар не совпадает с sample_submission.csv")
    q = pl.Series(scores)
    print(f"строк: {sub.height:,}; NaN/inf: 0; score: min={q.min():.4g}, "
          f"q50={q.median():.4g}, q99={q.quantile(0.99):.4g}, max={q.max():.4g}")
    sub.write_csv(SUBMISSION)
    print(f"записано: {SUBMISSION} ({SUBMISSION.stat().st_size / 1e6:.1f} MB)")


def pack_submission() -> None:
    header("7. УПАКОВКА")
    PACKED.unlink(missing_ok=True)
    uv = shutil.which("uv") or "uv"
    result = subprocess.run(
        [
            uv, "run", "python", "pack_submission.py", "submission.csv",
            "--candidates", "test.csv.gz", "--output", "submission-top10.txt",
        ],
        cwd=ROOT, capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(result.stderr.strip(), file=sys.stderr)
        raise SystemExit(f"pack_submission.py: код {result.returncode}")
    print(f"готово: {PACKED} ({PACKED.stat().st_size:,} байт)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="мало деревьев для проверки пайплайна")
    parser.add_argument("--rebuild", action="store_true", help="пересобрать кэш фич")
    parser.add_argument("--features-only", action="store_true",
                        help="только собрать/загрузить кэш фич, без обучения")
    args = parser.parse_args()
    n_estimators = 80 if args.quick else 1500
    patience = 15 if args.quick else 100
    started = time.perf_counter()

    train, test = build_or_load(args.rebuild)
    if args.features_only:
        print("кэш фич готов (--features-only)")
        return
    print("фичи: " + ", ".join(FEATURES))

    tr = train.filter(pl.col("day") <= 2)
    va = train.filter(pl.col("day") >= 3)
    va_metric, _ = positive_grouped(va)
    context = metric_context(va_metric)
    print(f"train 0..2: {tr.height:,}; val 3..4: {va.height:,}; "
          f"val-выдач с действием: {va_metric['search_id'].n_unique():,}")

    header("2. BASELINE pctr")
    base_rows = evaluate(va_metric, va_metric["pctr"].to_numpy(), "pctr")
    print_eval(base_rows)

    header("3. LGBMClassifier (early stopping по NDCG@10)")
    clf, clf_best, clf_time, clf_scores = fit_classifier(
        tr, va_metric, context, n_estimators, patience
    )
    clf_rows = evaluate(va_metric, clf_scores, "classifier")
    print_eval(clf_rows)
    print(f"best_iteration={clf_best}, обучение {clf_time:.1f} c")
    print_importance(clf, "LGBMClassifier")

    header("4. LGBMRanker: lambdarank vs rank_xendcg")
    ranker_results = {}
    for objective in ("lambdarank", "rank_xendcg"):
        model, best, train_time, scores = fit_ranker(
            tr, va_metric, objective, n_estimators, patience
        )
        rows = evaluate(va_metric, scores, objective)
        print_eval(rows)
        print(f"best_iteration={best}, обучение {train_time:.1f} c")
        ranker_results[objective] = (model, best, scores, rows[0][2])
        print_importance(model, f"LGBMRanker[{objective}]")

    best_ranker_name = max(ranker_results, key=lambda k: ranker_results[k][3])
    ranker, ranker_best, ranker_scores, ranker_val = ranker_results[best_ranker_name]
    print(f"\nлучший ranker: {best_ranker_name} ({ranker_val:.6f})")

    header("5. БЛЕНД CLASSIFIER + RANKER (по рангам внутри выдачи)")
    clf_rp = rank_pct(va_metric, clf_scores)
    rank_rp = rank_pct(va_metric, ranker_scores)
    blend_rows = []
    best_blend = (None, -1.0)
    for w in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0):
        scores = w * clf_rp + (1.0 - w) * rank_rp
        value = ndcg_at_10(va_metric.with_columns(pl.Series("score", scores)))
        blend_rows.append((w, value))
        if value > best_blend[1]:
            best_blend = (w, value)
        print(f"  w_clf={w:.1f}: ndcg@10={value:.6f}")
    print(f"лучший бленд: w_clf={best_blend[0]:.1f}, ndcg@10={best_blend[1]:.6f}")

    clf_val = clf_rows[0][2]
    candidates = {
        "classifier": (clf_val, None),
        f"ranker[{best_ranker_name}]": (ranker_val, None),
        f"blend[{best_blend[0]:.1f}]": (best_blend[1], best_blend[0]),
    }
    best_name = max(candidates, key=lambda k: candidates[k][0])
    best_val = candidates[best_name][0]
    print(f"\nИТОГО лучший вариант: {best_name} = {best_val:.6f} "
          f"(старый best {OLD_BEST:.6f}, Δ={best_val - OLD_BEST:+.6f})")

    if best_val <= OLD_BEST + 0.0005:
        print("CV не побил старый результат с запасом — submission не обновляю.")
        return

    header("5.1. ФИНАЛЬНОЕ ОБУЧЕНИЕ НА ДНЯХ 0..4")
    use_clf = best_name == "classifier" or best_name.startswith("blend")
    use_ranker = best_name.startswith("ranker") or best_name.startswith("blend")
    blend_w = candidates[best_name][1]

    clf_final = None
    ranker_final = None
    if use_clf:
        n_final = max(int(round(clf_best * 1.1)), clf_best)
        print(f"classifier: n_estimators={n_final} (best_iteration={clf_best})")
        t0 = time.perf_counter()
        clf_final = train_final_classifier(train, n_final)
        print(f"  обучен за {elapsed(t0)}")
    if use_ranker:
        n_final = max(int(round(ranker_best * 1.1)), ranker_best)
        print(f"ranker[{best_ranker_name}]: n_estimators={n_final} "
              f"(best_iteration={ranker_best})")
        t0 = time.perf_counter()
        ranker_final = train_final_ranker(train, best_ranker_name, n_final)
        print(f"  обучен за {elapsed(t0)}")

    if best_name.startswith("blend"):
        clf_scores = classifier_test_scores(clf_final, test)
        ranker_scores = ranker_final.predict(to_pandas(test))
        scores = (
            blend_w * rank_pct(test, clf_scores)
            + (1.0 - blend_w) * rank_pct(test, ranker_scores)
        )
    elif best_name == "classifier":
        scores = classifier_test_scores(clf_final, test)
    else:
        scores = ranker_final.predict(to_pandas(test))

    make_submission(test, scores)
    pack_submission()
    print(f"\nВсё готово за {elapsed(started)}")


if __name__ == "__main__":
    main()
