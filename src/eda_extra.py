"""Дополнительный EDA: текст, дневные срезы, adversarial validation, конверсия."""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "train.parquet"
TEST = ROOT / "data" / "test.parquet"

TRAIN_DAYS = [0, 1, 2, 3, 4]
TEST_DAYS = [8, 9, 10, 11, 12]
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
ADV_FEATURES = NUM_FEATURES + ["category", "location_id"]
CAT_FEATURES = ["category", "location_id"]


def header(title: str) -> None:
    print(f"\n{'=' * 92}\n{title}\n{'=' * 92}")


def fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def unique_count(path: Path, cols: list[str]) -> int:
    return (
        pl.scan_parquet(path)
        .select(cols)
        .unique()
        .select(pl.len())
        .collect(engine="streaming")
        .item()
    )


def common_count(a: Path, b: Path, cols: list[str]) -> int:
    left = pl.scan_parquet(a).select(cols).unique()
    right = pl.scan_parquet(b).select(cols).unique()
    return (
        left.join(right, on=cols, how="inner")
        .select(pl.len())
        .collect(engine="streaming")
        .item()
    )


def text_stats() -> None:
    header("ТЕКСТОВЫЕ КОЛОНКИ: УНИКАЛЬНОСТЬ, ПЕРЕСЕЧЕНИЕ, ДЛИНЫ")
    for name, cols in (
        ("query", ["query"]),
        ("title", ["title"]),
        ("(query,title)", ["query", "title"]),
    ):
        tr = unique_count(TRAIN, cols)
        te = unique_count(TEST, cols)
        common = common_count(TRAIN, TEST, cols)
        print(
            f"{name:<13} train={tr:>9,}  test={te:>9,}  common={common:>8,} "
            f"| {common / te:.2%} test, {common / tr:.2%} train"
        )

    print("\nдлины (null игнорируются):")
    print(f"{'col':<7} {'split':<6} {'words_med':>10} {'words_max':>10} "
          f"{'chars_med':>10} {'chars_max':>10}")
    expr = []
    for col in ("query", "title"):
        expr += [
            pl.col(col).str.count_matches(r"\S+").median().alias(f"{col}|w_med"),
            pl.col(col).str.count_matches(r"\S+").max().alias(f"{col}|w_max"),
            pl.col(col).str.len_chars().median().alias(f"{col}|c_med"),
            pl.col(col).str.len_chars().max().alias(f"{col}|c_max"),
        ]
    for name, path in (("train", TRAIN), ("test", TEST)):
        row = pl.scan_parquet(path).select(expr).collect(engine="streaming").row(0, named=True)
        for col in ("query", "title"):
            print(
                f"{col:<7} {name:<6} {row[f'{col}|w_med']:>10.0f} {row[f'{col}|w_max']:>10} "
                f"{row[f'{col}|c_med']:>10.0f} {row[f'{col}|c_max']:>10}"
            )


def daily_profile(path: Path, days: list[int], with_target: bool) -> None:
    lf = pl.scan_parquet(path)
    aggs = [
        pl.len().alias("rows"),
        pl.col("pctr").mean().alias("pctr_mean"),
        pl.col("pctr").median().alias("pctr_med"),
        pl.col("pctr").quantile(0.90).alias("pctr_q90"),
        pl.col("user_known").mean().alias("user_known"),
        pl.col("user_views_7d").median().alias("views_med"),
        pl.col("user_views_7d").quantile(0.90).alias("views_q90"),
        pl.col("user_logcat_hours_since_view").median().alias("logcat_h_med"),
        pl.col("price").median().alias("price_med"),
        pl.col("price").quantile(0.90).alias("price_q90"),
    ]
    if with_target:
        aggs += [
            (pl.col("target") == 1).mean().alias("target1"),
            (pl.col("target") == 3).mean().alias("target3"),
            (pl.col("target") > 0).mean().alias("target_pos"),
        ]
    df = (
        lf.filter(pl.col("day").is_in(days))
        .group_by("day")
        .agg(aggs)
        .sort("day")
        .collect(engine="streaming")
    )
    cols = df.columns
    print(" ".join(f"{c:>12}" for c in cols).replace("day", "day", 1))
    for row in df.iter_rows(named=True):
        print(" ".join(
            f"{row[c]:>12,}" if isinstance(row[c], int) else f"{fmt(row[c]):>12}"
            for c in cols
        ))


def print_daily() -> None:
    header("ДНЕВНЫЕ СРЕЗЫ ФИЧЕЙ (train, дни 0..4)")
    daily_profile(TRAIN, TRAIN_DAYS, with_target=True)
    header("ДНЕВНЫЕ СРЕЗЫ ФИЧЕЙ (test, дни 8..12)")
    daily_profile(TEST, TEST_DAYS, with_target=False)


def adversarial() -> None:
    header("ADVERSARIAL VALIDATION (train vs test, LightGBM)")
    n_sample = 300_000
    tr = (
        pl.read_parquet(TRAIN, columns=ADV_FEATURES)
        .sample(n=n_sample, seed=42)
        .with_columns(pl.lit(0, dtype=pl.Int8).alias("is_test"))
    )
    te = (
        pl.read_parquet(TEST, columns=ADV_FEATURES)
        .sample(n=n_sample, seed=42)
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("is_test"))
    )
    data = pl.concat([tr, te])
    pdf = data.to_pandas()
    y = pdf.pop("is_test").to_numpy()

    # общие категории из полного train+test, чтобы коды совпадали
    for col in CAT_FEATURES:
        values = sorted(
            set(
                pl.read_parquet(TRAIN, columns=[col])[col].unique().to_list()
                + pl.read_parquet(TEST, columns=[col])[col].unique().to_list()
            )
        )
        pdf[col] = pd.Categorical(pdf[col], categories=values)

    x_tr, x_va, y_tr, y_va = train_test_split(
        pdf, y, test_size=0.25, random_state=42, stratify=y
    )
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        feature_fraction=0.9,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    model.fit(
        x_tr,
        y_tr,
        eval_set=[(x_va, y_va)],
        eval_metric="auc",
        categorical_feature=CAT_FEATURES,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    proba = model.predict_proba(x_va)[:, 1]
    auc = roc_auc_score(y_va, proba)
    print(f"sample: {len(pdf):,} строк ({n_sample:,} train + {n_sample:,} test)")
    print(f"best_iteration={model.best_iteration_}, ROC-AUC (holdout 25%) = {auc:.5f}")

    importance = model.booster_.feature_importance(importance_type="gain")
    names = model.booster_.feature_name()
    total = importance.sum()
    order = np.argsort(importance)[::-1][:10]
    print("\nтоп-10 фич по gain:")
    for rank, idx in enumerate(order, 1):
        print(f"  {rank:>2}. {names[idx]:<34} gain={importance[idx] / total:>7.2%}")


def conversion() -> None:
    header("КОНВЕРСИЯ: user_item_views_7d И user_item_hours_since_view")
    lf = pl.scan_parquet(TRAIN)
    grouped = (
        lf.with_columns(
            (pl.col("user_item_views_7d") > 0).alias("item_viewed"),
            pl.col("user_item_hours_since_view").is_not_null().alias("hours_present"),
        )
        .group_by(["item_viewed", "hours_present"])
        .agg(
            pl.len().alias("rows"),
            (pl.col("target") > 0).mean().alias("conv_any"),
            (pl.col("target") == 1).mean().alias("conv_open"),
            (pl.col("target") == 3).mean().alias("conv_contact"),
        )
        .sort(["item_viewed", "hours_present"])
        .collect(engine="streaming")
    )
    print(f"{'item_viewed':>12} {'hours_present':>14} {'rows':>10} "
          f"{'any':>9} {'open':>9} {'contact':>9}")
    for row in grouped.iter_rows(named=True):
        print(
            f"{str(row['item_viewed']):>12} {str(row['hours_present']):>14} "
            f"{row['rows']:>10,} {row['conv_any']:>9.3%} "
            f"{row['conv_open']:>9.3%} {row['conv_contact']:>9.3%}"
        )


def main() -> None:
    text_stats()
    print_daily()
    adversarial()
    conversion()


if __name__ == "__main__":
    main()
