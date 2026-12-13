"""exp02: усиленные текстовые фичи поверх кэша exp01.

Считаем на УНИКАЛЬНЫХ заголовках/запросах (не по строкам), затем раскладываем
по строкам через индексы. Старый TF-IDF из exp01 берём из кэша.

Новые фичи:
  - word BM25 и char_wb 3..5 BM25;
  - двусторонний IDF-weighted coverage (query->title, title->query);
  - покрытие word-биграмм (plain и IDF);
  - совпадение первого/последнего токена, редкий токен (max IDF совпавшего);
  - точные подстроки (title_in_query, без пробелов);
  - within-search relative (rank/pct_rank/z/minus_mean/max_gap) для новых
    и старых текстовых фич;
  - кросс-фичи pctr x bm25_rel и цена относительно топ-1 по pctr / по bm25.

Валидация: train = дни 0..2, val = дни 3..4, модель rank_xendcg (как exp01).
"""
from __future__ import annotations

import argparse
import gc
import re
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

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
OUT_TRAIN = ROOT / "data" / "exp02_train_v2.parquet"
OUT_TEST = ROOT / "data" / "exp02_test_v2.parquet"
SEED = 42
BASELINE_CV = 0.293218

WORD_KW = dict(analyzer="word", token_pattern=r"(?u)\b\w+\b",
               ngram_range=(1, 1), min_df=3, max_features=200_000)
CHAR_KW = dict(analyzer="char_wb", ngram_range=(3, 5),
               min_df=5, max_features=200_000)
BIGRAM_KW = dict(analyzer="word", token_pattern=r"(?u)\b\w+\b",
                 ngram_range=(2, 2), min_df=3, max_features=200_000)

NEW_BASE = [
    "bm25_word", "bm25_char", "idf_cov_q2t", "idf_cov_t2q",
    "bigram_cov", "bigram_idf_cov",
    "first_token_match", "last_token_match",
    "max_idf_matched_frac", "rare_token_hit",
    "title_in_query", "q_nospace_in_title",
]
REL_BASE = [
    "bm25_word", "bm25_char", "idf_cov_q2t", "idf_cov_t2q", "bigram_idf_cov",
    "tfidf_char_cos", "tfidf_word_cos", "jaccard", "word_coverage",
]
NEW_REL = [f"{b}_{s}" for b in REL_BASE
           for s in ("rank", "pct_rank", "z", "minus_mean", "max_gap")]
NEW_CROSS = [
    "pctr_x_bm25_rel", "pctr_pct_rank_x_bm25_pct_rank",
    "price_ratio_top_pctr", "log_price_ratio_top_pctr", "bm25_minus_top_pctr",
    "price_ratio_top_bm25", "log_price_ratio_top_bm25", "pctr_minus_top_bm25",
]
NEW_FEATURES = NEW_BASE + NEW_REL + NEW_CROSS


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


# --------------------------------------------------------------------------- #
# sparse helpers
# --------------------------------------------------------------------------- #
def _bin(M) -> sp.csr_matrix:
    B = M.tocsr(copy=True)
    B.data[:] = 1.0
    return B


def _row_lens(M) -> np.ndarray:
    return np.asarray(M.sum(axis=1)).ravel().astype(np.float32)


def row_max(M, weights: np.ndarray) -> np.ndarray:
    M = M.tocsr()
    vals = (M.data * weights[M.indices]).astype(np.float32)
    out = np.zeros(M.shape[0], dtype=np.float32)
    lengths = np.diff(M.indptr)
    nz = lengths > 0
    if nz.any():
        out[nz] = np.maximum.reduceat(vals, M.indptr[:-1][nz])
    return out


def bm25_scores(Q, T, idf: np.ndarray, avgdl: float,
                k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    T = T.tocsr()
    n = T.shape[0]
    lens = _row_lens(T)
    den = (k1 * (1.0 - b + b * lens / max(avgdl, 1e-6))).astype(np.float32)
    rows = np.repeat(np.arange(n), np.diff(T.indptr))
    W = T.copy()
    W.data = idf[W.indices] * W.data * (k1 + 1.0) / (W.data + den[rows])
    Qb = _bin(Q)
    return np.asarray(Qb.multiply(W).sum(axis=1)).ravel().astype(np.float32)


def weighted_cov(A, B, idf: np.ndarray) -> np.ndarray:
    Ab = _bin(A)
    Bb = _bin(B)
    M = Ab.multiply(Bb).tocsr()
    M.data = M.data * idf[M.indices]
    num = np.asarray(M.sum(axis=1)).ravel().astype(np.float32)
    D = Ab.copy()
    D.data = D.data * idf[D.indices]
    den = np.asarray(D.sum(axis=1)).ravel().astype(np.float32)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0).astype(np.float32)


def matched_max_idf(A, B, idf: np.ndarray) -> np.ndarray:
    M = _bin(A).multiply(_bin(B)).tocsr()
    return row_max(M, idf)


def col_hit(T, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    out = np.zeros(len(rows), dtype=np.float32)
    valid = cols >= 0
    if valid.any():
        sub = T[rows[valid], cols[valid]]
        out[valid] = (np.asarray(sub).ravel() > 0).astype(np.float32)
    return out


# --------------------------------------------------------------------------- #
# feature build
# --------------------------------------------------------------------------- #
def fit_idf_vocab(texts: list[str], **kw) -> tuple[np.ndarray, dict[str, int]]:
    vec = TfidfVectorizer(lowercase=False, dtype=np.float32, norm=None,
                          sublinear_tf=False, **kw)
    t0 = time.perf_counter()
    vec.fit(texts)
    print(f"  fit {kw.get('analyzer')} {kw.get('ngram_range')}: "
          f"vocab={len(vec.vocabulary_):,} ({elapsed(t0)})")
    return vec.idf_.astype(np.float32), vec.vocabulary_


def bm25_idf_from_sklearn(idf: np.ndarray, n_docs: int) -> np.ndarray:
    df = (1.0 + n_docs) / np.exp(idf - 1.0) - 1.0
    out = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
    return np.maximum(out, 0.0).astype(np.float32)


def build_matrices(train: pl.DataFrame, test: pl.DataFrame):
    all_t = pl.concat([train["t"], test["t"]]).unique().sort()
    all_q = pl.concat([train["q"], test["q"]]).unique().sort()
    all_t_list = all_t.to_list()
    all_q_list = all_q.to_list()
    tmap = all_t.to_frame("t").with_row_index("t_idx")
    qmap = all_q.to_frame("q").with_row_index("q_idx")
    train = train.join(tmap, on="t", how="left").join(qmap, on="q", how="left")
    test = test.join(tmap, on="t", how="left").join(qmap, on="q", how="left")
    print(f"  уникальных заголовков: {len(all_t_list):,}; запросов: {len(all_q_list):,}")

    train_titles = train["t"].unique().to_list()
    n_docs = len(train_titles)
    print(f"  корпус для IDF (train titles): {n_docs:,}")

    idf_word, vocab_word = fit_idf_vocab(train_titles, **WORD_KW)
    idf_char, vocab_char = fit_idf_vocab(train_titles, **CHAR_KW)
    idf_bi, vocab_bi = fit_idf_vocab(train_titles, **BIGRAM_KW)

    def make(vocab, kw):
        return CountVectorizer(vocabulary=vocab, lowercase=False,
                               dtype=np.float32, **kw)

    cv_word = make(vocab_word, WORD_KW)
    cv_char = make(vocab_char, CHAR_KW)
    cv_bi = make(vocab_bi, BIGRAM_KW)

    t0 = time.perf_counter()
    T_word = cv_word.transform(all_t_list).tocsr()
    Q_word = cv_word.transform(all_q_list).tocsr()
    print(f"  transform word: {elapsed(t0)}  nnz(T)={T_word.nnz:,}")

    t0 = time.perf_counter()
    T_char = cv_char.transform(all_t_list).tocsr()
    Q_char = cv_char.transform(all_q_list).tocsr()
    print(f"  transform char: {elapsed(t0)}  nnz(T)={T_char.nnz:,}")

    t0 = time.perf_counter()
    T_bi = cv_bi.transform(all_t_list).tocsr()
    Q_bi = cv_bi.transform(all_q_list).tocsr()
    print(f"  transform bigram: {elapsed(t0)}  nnz(T)={T_bi.nnz:,}")

    avgdl_word = float(_row_lens(T_word).mean())
    avgdl_char = float(_row_lens(T_char).mean())
    bmidf_word = bm25_idf_from_sklearn(idf_word, n_docs)
    bmidf_char = bm25_idf_from_sklearn(idf_char, n_docs)

    # per-query idf stats
    Qw_idf = Q_word.copy()
    Qw_idf.data = Qw_idf.data * idf_word[Qw_idf.indices]
    sum_idf_q = np.asarray(Qw_idf.sum(axis=1)).ravel().astype(np.float32)
    max_idf_q = row_max(Q_word, idf_word)

    # first / last token columns in the word vocab
    tok_re = re.compile(r"\w+", re.UNICODE)
    first_col = np.full(len(all_q_list), -1, dtype=np.int64)
    last_col = np.full(len(all_q_list), -1, dtype=np.int64)
    for i, q in enumerate(all_q_list):
        toks = tok_re.findall(q)
        if toks:
            first_col[i] = vocab_word.get(toks[0], -1)
            last_col[i] = vocab_word.get(toks[-1], -1)

    ctx = dict(
        T_word=T_word, Q_word=Q_word, T_char=T_char, Q_char=Q_char,
        T_bi=T_bi, Q_bi=Q_bi,
        idf_word=idf_word, idf_char=idf_char, idf_bi=idf_bi,
        bmidf_word=bmidf_word, bmidf_char=bmidf_char,
        avgdl_word=avgdl_word, avgdl_char=avgdl_char,
        sum_idf_q=sum_idf_q, max_idf_q=max_idf_q,
        first_col=first_col, last_col=last_col,
        n_bi=T_bi.shape[1],
    )
    return train, test, ctx


def compute_row_features(df: pl.DataFrame, ctx: dict, chunk: int = 100_000) -> pl.DataFrame:
    n = df.height
    ti_all = df["t_idx"].to_numpy()
    qi_all = df["q_idx"].to_numpy()
    out = {k: np.empty(n, dtype=np.float32) for k in NEW_BASE}
    t0 = time.perf_counter()
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        ti = ti_all[start:stop]
        qi = qi_all[start:stop]
        Tw = ctx["T_word"][ti]
        Qw = ctx["Q_word"][qi]
        Tc = ctx["T_char"][ti]
        Qc = ctx["Q_char"][qi]
        Tb = ctx["T_bi"][ti]
        Qb = ctx["Q_bi"][qi]

        out["bm25_word"][start:stop] = bm25_scores(
            Qw, Tw, ctx["bmidf_word"], ctx["avgdl_word"])
        out["bm25_char"][start:stop] = bm25_scores(
            Qc, Tc, ctx["bmidf_char"], ctx["avgdl_char"])
        out["idf_cov_q2t"][start:stop] = weighted_cov(Qw, Tw, ctx["idf_word"])
        out["idf_cov_t2q"][start:stop] = weighted_cov(Tw, Qw, ctx["idf_word"])
        out["bigram_cov"][start:stop] = weighted_cov(
            Qb, Tb, np.ones(ctx["n_bi"], dtype=np.float32))
        out["bigram_idf_cov"][start:stop] = weighted_cov(Qb, Tb, ctx["idf_bi"])

        maxm = matched_max_idf(Qw, Tw, ctx["idf_word"])
        sum_q = ctx["sum_idf_q"][qi]
        out["max_idf_matched_frac"][start:stop] = np.divide(
            maxm, sum_q, out=np.zeros_like(maxm), where=sum_q > 0)
        out["rare_token_hit"][start:stop] = (
            maxm >= ctx["max_idf_q"][qi] - 1e-6).astype(np.float32)

        out["first_token_match"][start:stop] = col_hit(
            ctx["T_word"], ti, ctx["first_col"][qi])
        out["last_token_match"][start:stop] = col_hit(
            ctx["T_word"], ti, ctx["last_col"][qi])
        if start == 0 or stop == n or (start // chunk) % 10 == 0:
            print(f"    rows {stop:,}/{n:,} ({elapsed(t0)})")
    out["title_in_query"] = (
        df["q"].str.contains(df["t"], literal=True).fill_null(False)
        .cast(pl.Float32).to_numpy())
    out["q_nospace_in_title"] = (
        df["q"].str.replace_all(" ", "").str.contains(
            df["t"].str.replace_all(" ", ""), literal=True
        ).fill_null(False).cast(pl.Float32).to_numpy())
    return pl.DataFrame({k: out[k] for k in NEW_BASE})


def add_relative(df: pl.DataFrame) -> pl.DataFrame:
    for base in REL_BASE:
        if base not in df.columns:
            continue
        rank = f"__{base}_rank"
        mean = f"__{base}_mean"
        std = f"__{base}_std"
        mx = f"__{base}_max"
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
        ).rename({rank: f"{base}_rank"}).drop(
            [mean, std, mx, "__size"]
        )
    return df


def add_cross(df: pl.DataFrame) -> pl.DataFrame:
    top_p = (
        df.sort(["pctr", "item_id"], descending=[True, False])
        .group_by("search_id", maintain_order=True)
        .agg(
            pl.col("price").first().alias("__price_top_pctr"),
            pl.col("bm25_word").first().alias("__bm25_top_pctr"),
        )
    )
    top_b = (
        df.sort(["bm25_word", "item_id"], descending=[True, False])
        .group_by("search_id", maintain_order=True)
        .agg(
            pl.col("price").first().alias("__price_top_bm25"),
            pl.col("pctr").first().alias("__pctr_top_bm25"),
        )
    )
    df = df.join(top_p, on="search_id", how="left").join(top_b, on="search_id", how="left")
    df = df.with_columns(
        (pl.col("pctr") * pl.col("bm25_word_minus_mean")).alias("pctr_x_bm25_rel"),
        (pl.col("pctr_pct_rank") * pl.col("bm25_word_pct_rank")).alias(
            "pctr_pct_rank_x_bm25_pct_rank"),
        (pl.col("price") / (pl.col("__price_top_pctr") + 1.0)).alias("price_ratio_top_pctr"),
        ((pl.col("price") + 1.0) / (pl.col("__price_top_pctr") + 1.0)).log().alias(
            "log_price_ratio_top_pctr"),
        (pl.col("bm25_word") - pl.col("__bm25_top_pctr")).alias("bm25_minus_top_pctr"),
        (pl.col("price") / (pl.col("__price_top_bm25") + 1.0)).alias("price_ratio_top_bm25"),
        ((pl.col("price") + 1.0) / (pl.col("__price_top_bm25") + 1.0)).log().alias(
            "log_price_ratio_top_bm25"),
        (pl.col("pctr") - pl.col("__pctr_top_bm25")).alias("pctr_minus_top_bm25"),
    ).drop(["__price_top_pctr", "__bm25_top_pctr",
            "__price_top_bm25", "__pctr_top_bm25"])
    return df


def build(sample: int | None = None) -> None:
    header("1. СБОРКА ТЕКСТОВЫХ ФИЧ")
    t_all = time.perf_counter()
    cols = ["search_id", "item_id", "day", "query", "title"]
    train = pl.read_parquet(TRAIN, columns=cols + ["target"])
    test = pl.read_parquet(TEST, columns=cols)
    if sample:
        train = train.head(sample)
        test = test.head(max(sample // 3, 1000))
        print(f"  SAMPLE: train={train.height:,}, test={test.height:,}")

    train = train.with_columns(norm_expr("query").alias("q"),
                               norm_expr("title").alias("t"))
    test = test.with_columns(norm_expr("query").alias("q"),
                             norm_expr("title").alias("t"))

    train, test, ctx = build_matrices(train, test)

    print("  считаю фичи train ...")
    t0 = time.perf_counter()
    ftr = compute_row_features(train, ctx)
    print(f"  train features: {elapsed(t0)}")
    print("  считаю фичи test ...")
    t0 = time.perf_counter()
    fte = compute_row_features(test, ctx)
    print(f"  test features: {elapsed(t0)}")

    # освобождаем разреженные матрицы до обучения
    del ctx
    gc.collect()

    print("  relative + cross ...")
    t0 = time.perf_counter()
    cache_tr = pl.read_parquet(CACHE_TRAIN)
    cache_te = pl.read_parquet(CACHE_TEST)
    keys = ["search_id", "item_id"]
    if sample:
        tr = (train.select(keys).with_row_index("__i")
              .join(cache_tr, on=keys, how="left").sort("__i").drop("__i"))
        te = (test.select(keys).with_row_index("__i")
              .join(cache_te, on=keys, how="left").sort("__i").drop("__i"))
    else:
        assert cache_tr.select(keys).equals(train.select(keys))
        assert cache_te.select(keys).equals(test.select(keys))
        tr = cache_tr
        te = cache_te
    assert tr.height == ftr.height and te.height == fte.height
    tr = pl.concat([tr, ftr], how="horizontal")
    te = pl.concat([te, fte], how="horizontal")
    tr = add_relative(tr)
    te = add_relative(te)
    tr = add_cross(tr)
    te = add_cross(te)
    print(f"  relative+cross: {elapsed(t0)}")

    if sample:
        print("\n  SAMPLE-режим: сохраняю только sample-кэш")
        tr.write_parquet(ROOT / "data" / "exp02_train_sample.parquet", compression="zstd")
        te.write_parquet(ROOT / "data" / "exp02_test_sample.parquet", compression="zstd")
        print(f"  новых фич: {len(NEW_FEATURES)}; строк train={tr.height:,}")
        print(tr.select(NEW_FEATURES).describe())
        return

    tr.write_parquet(OUT_TRAIN, compression="zstd")
    te.write_parquet(OUT_TEST, compression="zstd")
    print(f"  сохранено: {OUT_TRAIN.name} ({OUT_TRAIN.stat().st_size / 1e6:.0f} MB), "
          f"{OUT_TEST.name} ({OUT_TEST.stat().st_size / 1e6:.0f} MB)")
    print(f"  всего фич: {len([c for c in tr.columns if c not in ('search_id','item_id','day','target')])}")
    print(f"  сборка: {elapsed(t_all)}")


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def load_eval() -> tuple[pl.DataFrame, list[str]]:
    df = pl.read_parquet(OUT_TRAIN)
    old = pl.read_parquet(CACHE_TRAIN, n_rows=1).columns
    base = [c for c in old if c not in ("search_id", "item_id", "day", "target")]
    return df, base + NEW_FEATURES


def positive_grouped(df: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray]:
    df = df.filter(pl.col("target").sum().over("search_id") > 0).sort("search_id")
    groups = (df.group_by("search_id", maintain_order=True)
              .agg(pl.len().alias("n"))["n"].to_numpy().astype(np.int32))
    return df, groups


def to_pandas(df: pl.DataFrame, features: list[str]):
    pdf = df.select(features).to_pandas()
    for col in features:
        pdf[col] = pdf[col].astype("int32" if col == "category_code" else "float32")
    return pdf


def evaluate(frame: pl.DataFrame, scores: np.ndarray, name: str) -> list[tuple]:
    tmp = frame.with_columns(pl.Series("score", np.asarray(scores, dtype=np.float64)))
    rows = []
    for label, part in [("all", tmp)] + [(f"day={d}", tmp.filter(pl.col("day") == d))
                                         for d in (3, 4)]:
        details = ndcg_details(part)
        value = float(details["ndcg"].mean()) if details.height else float("nan")
        rows.append((name, label, value, details.height))
    return rows


def print_eval(rows: list[tuple]) -> None:
    print(f"\n{'model':<34} {'split':<8} {'ndcg@10':>10} {'searches':>10}")
    for name, split, value, n in rows:
        print(f"{name:<34} {split:<8} {value:>10.6f} {n:>10,}")


def fit_eval(train: pl.DataFrame, val: pl.DataFrame, features: list[str],
             name: str, n_estimators: int = 1500, patience: int = 100):
    tr_pos, g_tr = positive_grouped(train)
    va_metric, g_va = positive_grouped(val)
    x_tr = to_pandas(tr_pos, features)
    y_tr = tr_pos["target"].to_numpy().astype(np.int32)
    x_va = to_pandas(va_metric, features)
    y_va = va_metric["target"].to_numpy().astype(np.int32)

    model = lgb.LGBMRanker(
        objective="rank_xendcg", n_estimators=n_estimators,
        learning_rate=0.05, num_leaves=31, min_child_samples=200,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, max_bin=127,
        label_gain=[0, 1, 2, 3], lambdarank_truncation_level=10,
        metric="ndcg", eval_at=[10], n_jobs=-1, random_state=SEED, verbose=-1,
    )
    t0 = time.perf_counter()
    model.fit(
        x_tr, y_tr, group=g_tr,
        eval_set=[(x_va, y_va)], eval_group=[g_va],
        categorical_feature=["category_code"],
        callbacks=[lgb.early_stopping(patience, first_metric_only=True, verbose=False),
                   lgb.log_evaluation(0)],
    )
    best = int(model.best_iteration_ or n_estimators)
    scores = model.predict(x_va)
    rows = evaluate(va_metric, scores, name)
    print_eval(rows)
    print(f"  best_iteration={best}, обучение {time.perf_counter() - t0:.1f} c")
    return model, rows


def print_importance(model, features: list[str], top: int = 25) -> None:
    imp = model.booster_.feature_importance(importance_type="gain")
    names = model.booster_.feature_name()
    total = imp.sum()
    order = np.argsort(imp)[::-1][:top]
    new_share = sum(v for i, v in enumerate(imp) if names[i] in NEW_FEATURES) / total
    print(f"\nтоп-{top} фич (gain), доля новых = {new_share:.1%}:")
    for r, i in enumerate(order, 1):
        mark = " *" if names[i] in NEW_FEATURES else ""
        print(f"  {r:>2}. {names[i]:<40} {imp[i] / total:>7.2%}{mark}")


def run_eval(drop_user: bool = False) -> None:
    header("2. CV: rank_xendcg")
    df, features = load_eval()
    tr = df.filter(pl.col("day") <= 2)
    va = df.filter(pl.col("day") >= 3)
    print(f"train 0..2: {tr.height:,}; val 3..4: {va.height:,}; фич: {len(features)}")

    # AUC новых фич на val (быстрая проверка сигнала)
    from sklearn.metrics import roc_auc_score
    va_pos = va.filter(pl.col("target").sum().over("search_id") > 0)
    y = (va_pos["target"] > 0).cast(pl.Int8).to_numpy()
    print("\nAUC новых базовых фич (val, target>0):")
    for c in NEW_BASE + ["pctr", "tfidf_char_cos", "tfidf_word_cos"]:
        x = va_pos[c].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
        print(f"  {c:<24} {roc_auc_score(y, x):.4f}")

    model, rows = fit_eval(tr, va, features, "exp02: 49 + new text")
    print_importance(model, features)

    if drop_user:
        drop = {"user_views_7d", "user_logcat_hours_since_view",
                "logcat_hours_centered", "user_logcat_views_7d"}
        feats2 = [f for f in features if f not in drop]
        header("3. CV: без сырых user-фич")
        print("удалены: " + ", ".join(sorted(drop)))
        fit_eval(tr, va, feats2, "exp02: без user raw")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None,
                        help="ограничить строки для быстрой проверки")
    parser.add_argument("--rebuild", action="store_true", help="пересобрать фичи")
    parser.add_argument("--no-eval", action="store_true", help="только собрать фичи")
    parser.add_argument("--drop-user", action="store_true",
                        help="дополнительно проверить модель без сырых user-фич")
    args = parser.parse_args()

    if args.rebuild or not (OUT_TRAIN.exists() and OUT_TEST.exists()):
        build(args.sample)
    else:
        header("1. ФИЧИ")
        print(f"загружен кэш: {OUT_TRAIN.name}, {OUT_TEST.name}")

    if not args.no_eval:
        run_eval(args.drop_user)


if __name__ == "__main__":
    main()
