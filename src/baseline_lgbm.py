"""Первый ML-бейзлайн: LGBMRanker (lambdarank) vs LGBMClassifier (multiclass).

Валидация: train = дни [0,1,2], val = дни [3,4].
Финальная модель (лучшая по val NDCG@10) обучается на всех днях 0..4,
строит submission.csv и упаковывает submission-top10.txt.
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

from metrics import ndcg_at_10, ndcg_details

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
warnings.filterwarnings("ignore", message=".*eval_at.*")

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "train.parquet"
TEST = ROOT / "data" / "test.parquet"
SUBMISSION = ROOT / "submission.csv"
PACKED = ROOT / "submission-top10.txt"
SEED = 42

NUM_FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
GROUP_FEATURES = [
    "search_size",
    "pctr_minus_mean",
    "pctr_rank",
    "price_vs_median",
]
CAT_FEATURES = ["category", "location_id"]
FEATURES = NUM_FEATURES + GROUP_FEATURES + CAT_FEATURES


def header(title: str) -> None:
    print(f"\n{'=' * 88}\n{title}\n{'=' * 88}")


def elapsed(t0: float) -> str:
    return f"{time.perf_counter() - t0:.1f} c"


def build_cat_maps() -> dict[str, dict[int, int]]:
    maps = {}
    for col in CAT_FEATURES:
        values = (
            pl.concat(
                [
                    pl.read_parquet(TRAIN, columns=[col]),
                    pl.read_parquet(TEST, columns=[col]),
                ]
            )[col]
            .unique()
            .sort()
            .to_list()
        )
        maps[col] = {int(v): i for i, v in enumerate(values)}
    return maps


def build_features(path: Path, cat_maps: dict[str, dict[int, int]]) -> pl.DataFrame:
    lf = pl.scan_parquet(path)
    has_target = "target" in lf.collect_schema()
    columns = ["search_id", "item_id", "day"] + NUM_FEATURES + CAT_FEATURES
    if has_target:
        columns.append("target")

    price_median = pl.col("price").median().over("search_id")
    df = (
        lf.select(columns)
        .with_columns(
            pl.len().over("search_id").alias("search_size"),
            (pl.col("pctr") - pl.col("pctr").mean().over("search_id")).alias("pctr_minus_mean"),
            pl.col("pctr").rank("dense", descending=True).over("search_id").alias("pctr_rank"),
            pl.when(price_median > 0)
            .then(pl.col("price") / price_median)
            .otherwise(None)
            .alias("price_vs_median"),
        )
        .collect(engine="streaming")
    )
    if not has_target:
        df = df.with_columns(pl.lit(None, dtype=pl.Int8).alias("target"))
    for col in CAT_FEATURES:
        df = df.with_columns(
            pl.col(col).replace_strict(cat_maps[col], return_dtype=pl.Int32).alias(col)
        )
    return df


def to_pandas(df: pl.DataFrame) -> pd.DataFrame:
    pdf = df.select(FEATURES).to_pandas()
    for col in NUM_FEATURES + GROUP_FEATURES:
        pdf[col] = pdf[col].astype("float32")
    for col in CAT_FEATURES:
        pdf[col] = pdf[col].astype("int32")
    return pdf


def positive_grouped(df: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray]:
    """Оставить выдачи с sum(target)>0, отсортировать по search_id, вернуть группы."""
    df = df.filter(pl.col("target").sum().over("search_id") > 0).sort("search_id")
    sizes = (
        df.group_by("search_id", maintain_order=True)
        .agg(pl.len().alias("n"))["n"]
        .to_numpy()
        .astype(np.int32)
    )
    return df, sizes


def ranker_data(df: pl.DataFrame) -> tuple:
    df, groups = positive_grouped(df)
    return to_pandas(df), df["target"].to_numpy().astype(np.int32), groups, df


def classifier_data(df: pl.DataFrame) -> tuple:
    y = df["target"].to_numpy()
    y = np.where(y == 3, 2, y).astype(np.int32)
    return to_pandas(df), y, df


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
    print(f"\n{'model':<12} {'split':<8} {'ndcg@10':>10} {'searches':>10}")
    for name, split, value, n in rows:
        print(f"{name:<12} {split:<8} {value:>10.6f} {n:>10,}")


def fit_ranker(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    n_estimators: int,
) -> tuple[lgb.LGBMRanker, int, float]:
    x_tr, y_tr, g_tr, _ = ranker_data(train_df)
    x_va, y_va, g_va, _ = ranker_data(val_df)
    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.9,
        max_bin=127,
        label_gain=[0, 1, 2, 3],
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
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    best = int(model.best_iteration_ or n_estimators)
    return model, best, time.perf_counter() - t0


def fit_classifier(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    n_estimators: int,
) -> tuple[lgb.LGBMClassifier, int, float]:
    x_tr, y_tr, _ = classifier_data(train_df)
    x_va, y_va, _ = classifier_data(val_df)
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.9,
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
        eval_metric="multi_logloss",
        categorical_feature=CAT_FEATURES,
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    best = int(model.best_iteration_ or n_estimators)
    return model, best, time.perf_counter() - t0


def classifier_scores(model: lgb.LGBMClassifier, df: pl.DataFrame) -> np.ndarray:
    proba = model.predict_proba(to_pandas(df))
    return 1.0 * proba[:, 1] + 3.0 * proba[:, 2]


def print_importance(model, name: str, top: int = 12) -> None:
    importance = model.booster_.feature_importance(importance_type="gain")
    names = model.booster_.feature_name()
    total = importance.sum()
    order = np.argsort(importance)[::-1][:top]
    print(f"\nтоп-{top} фич ({name}, gain):")
    for rank, idx in enumerate(order, 1):
        print(f"  {rank:>2}. {names[idx]:<34} {importance[idx] / total:>7.2%}")


def make_submission(model, kind: str, test_df: pl.DataFrame) -> pl.DataFrame:
    header("ПРЕДСКАЗАНИЕ НА TEST И SUBMISSION")
    if kind == "ranker":
        scores = model.predict(to_pandas(test_df)).astype(np.float64)
    else:
        scores = classifier_scores(model, test_df).astype(np.float64)

    test_keys = test_df.select(["search_id", "item_id"])
    sub = pl.DataFrame(
        {
            "search_id": test_keys["search_id"],
            "item_id": test_keys["item_id"],
            "score": scores,
        }
    )

    sample = pl.read_csv(ROOT / "sample_submission.csv", columns=["search_id", "item_id"])
    assert sub.height == sample.height == 979_632, (sub.height, sample.height)
    assert not sub.select(["search_id", "item_id"]).is_duplicated().any()
    assert np.isfinite(scores).all(), "есть NaN/inf в score"
    if not sub.select(["search_id", "item_id"]).sort(["search_id", "item_id"]).equals(
        sample.sort(["search_id", "item_id"])
    ):
        raise ValueError("набор пар search_id,item_id не совпадает с sample_submission")

    q = pl.Series(scores)
    print(f"строк: {sub.height:,}; NaN/inf: 0; дубликатов пар: 0; "
          f"score: min={q.min():.4g}, q50={q.median():.4g}, "
          f"q99={q.quantile(0.99):.4g}, max={q.max():.4g}")
    print("пары совпадают с sample_submission.csv: да")
    sub.write_csv(SUBMISSION)
    print(f"записано: {SUBMISSION} ({SUBMISSION.stat().st_size / 1e6:.1f} MB)")
    return sub


def pack_submission() -> None:
    header("УПАКОВКА SUBMISSION (pack_submission.py)")
    PACKED.unlink(missing_ok=True)
    uv = shutil.which("uv") or "uv"
    command = [
        uv, "run", "python", "pack_submission.py", "submission.csv",
        "--candidates", "test.csv.gz", "--output", "submission-top10.txt",
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.returncode != 0:
        print(result.stderr.strip(), file=sys.stderr)
        raise SystemExit(f"pack_submission.py завершился с кодом {result.returncode}")
    print(f"готово: {PACKED} ({PACKED.stat().st_size:,} байт)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="мало итераций для проверки пайплайна")
    args = parser.parse_args()
    n_estimators = 40 if args.quick else 1200
    started = time.perf_counter()

    header("1. ПРИЗНАКИ")
    cat_maps = build_cat_maps()
    t0 = time.perf_counter()
    train = build_features(TRAIN, cat_maps)
    test = build_features(TEST, cat_maps)
    print(f"train {train.height:,} строк, test {test.height:,} строк; фич: {len(FEATURES)}; "
          f"{elapsed(t0)}")
    print("фичи: " + ", ".join(FEATURES))

    tr = train.filter(pl.col("day") <= 2)
    va = train.filter(pl.col("day") >= 3)
    print(f"train days 0..2: {tr.height:,}; val days 3..4: {va.height:,}; "
          f"val выдач с действием: {positive_grouped(va)[0]['search_id'].n_unique():,}")

    header("2. ВАЛИДАЦИЯ: NDCG@10")
    base_rows = evaluate(va, va["pctr"].to_numpy(), "pctr")
    print_eval(base_rows)

    header("3a. LGBMRanker (lambdarank)")
    ranker, ranker_best, ranker_time = fit_ranker(tr, va, n_estimators)
    ranker_rows = evaluate(va, ranker.predict(to_pandas(va)), "ranker")
    print_eval(ranker_rows)
    print(f"best_iteration={ranker_best}, обучение {ranker_time:.1f} c")
    print_importance(ranker, "LGBMRanker")

    header("3b. LGBMClassifier (multiclass 0/1/3)")
    clf, clf_best, clf_time = fit_classifier(tr, va, n_estimators)
    clf_rows = evaluate(va, classifier_scores(clf, va), "classifier")
    print_eval(clf_rows)
    print(f"best_iteration={clf_best}, обучение {clf_time:.1f} c")
    print_importance(clf, "LGBMClassifier")

    ranker_val = ranker_rows[0][2]
    clf_val = clf_rows[0][2]
    winner = "ranker" if ranker_val >= clf_val else "classifier"
    print(f"\nпобедитель по val NDCG@10 (all): {winner} "
          f"({max(ranker_val, clf_val):.6f} vs {min(ranker_val, clf_val):.6f})")

    header("4. ФИНАЛЬНОЕ ОБУЧЕНИЕ НА ДНЯХ 0..4")
    if winner == "ranker":
        n_final = max(int(round(ranker_best * 1.1)), ranker_best)
        print(f"LGBMRanker, n_estimators={n_final} (best_iteration={ranker_best})")
        t0 = time.perf_counter()
        x_all, y_all, g_all, _ = ranker_data(train)
        final = lgb.LGBMRanker(
            objective="lambdarank", n_estimators=n_final, learning_rate=0.05,
            num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.9, max_bin=127, label_gain=[0, 1, 2, 3],
            metric="ndcg", eval_at=[10], n_jobs=-1, random_state=SEED, verbose=-1,
        )
        final.fit(x_all, y_all, group=g_all, categorical_feature=CAT_FEATURES)
        print(f"обучено за {elapsed(t0)}")
    else:
        n_final = max(int(round(clf_best * 1.1)), clf_best)
        print(f"LGBMClassifier, n_estimators={n_final} (best_iteration={clf_best})")
        t0 = time.perf_counter()
        x_all, y_all, _ = classifier_data(train)
        final = lgb.LGBMClassifier(
            objective="multiclass", num_class=3, n_estimators=n_final,
            learning_rate=0.05, num_leaves=31, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.9, max_bin=127,
            n_jobs=-1, random_state=SEED, verbose=-1,
        )
        final.fit(x_all, y_all, categorical_feature=CAT_FEATURES)
        print(f"обучено за {elapsed(t0)}")

    make_submission(final, winner, test)
    pack_submission()
    print(f"\nВсё готово за {elapsed(started)}")


if __name__ == "__main__":
    main()
