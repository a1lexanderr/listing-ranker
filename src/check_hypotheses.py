"""Быстрая проверка гипотез перед exp01.

1. Уникальность location_id/category внутри search_id.
2. Adversarial AUC и val NDCG для вариантов фич:
   - base: сырой location_id (cat) + сырой user_logcat_hours_since_view;
   - no_loc: без location_id, вместо него loc_freq и price/loc_median;
   - no_loc_no_hours: то же, но без сырых logcat hours;
   - no_loc_hours_centered: то же, но logcat hours центрированы внутри дня.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from metrics import ndcg_at_10

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
warnings.filterwarnings("ignore", message=".*eval_at.*")

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "train.parquet"
TEST = ROOT / "data" / "test.parquet"

NUM = [
    "pctr", "price", "item_age_days", "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
GROUP = ["search_size", "pctr_minus_mean", "pctr_rank", "price_vs_median"]
EXTRA = ["loc_freq", "price_vs_loc_median", "logcat_hours_centered"]
BASE = NUM + GROUP + ["category", "location_id"]
NO_LOC = NUM + GROUP + ["category"] + EXTRA[:2]
NO_LOC_NO_HOURS = [c for c in NO_LOC if c != "user_logcat_hours_since_view"]
NO_LOC_CENTERED = [c for c in NO_LOC if c != "user_logcat_hours_since_view"] + [
    "logcat_hours_centered"
]
VARIANTS = {
    "base": BASE,
    "no_loc": NO_LOC,
    "no_loc_no_hours": NO_LOC_NO_HOURS,
    "no_loc_hours_centered": NO_LOC_CENTERED,
}
CAT = ["category"]
CAT_ALL = ["category", "location_id"]


def build(path: Path, loc_stats: tuple[dict, dict, float]) -> pl.DataFrame:
    lf = pl.scan_parquet(path)
    has_target = "target" in lf.collect_schema()
    cols = ["search_id", "item_id", "day"] + NUM + ["category", "location_id"]
    if has_target:
        cols.append("target")
    price_median = pl.col("price").median().over("search_id")
    df = (
        lf.select(cols)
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

    freq_map, median_map, global_median = loc_stats
    df = df.with_columns(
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
        (
            pl.col("user_logcat_hours_since_view")
            - pl.col("user_logcat_hours_since_view").median().over("day")
        ).alias("logcat_hours_centered"),
    )
    return df


def loc_statistics() -> tuple[dict, dict, float]:
    stats = (
        pl.scan_parquet(TRAIN)
        .group_by("location_id")
        .agg(
            pl.len().alias("n"),
            pl.col("price").median().alias("med"),
        )
        .collect(engine="streaming")
    )
    global_median = float(pl.scan_parquet(TRAIN).select(pl.col("price").median()).collect().item())
    freq = {int(r["location_id"]): float(np.log1p(r["n"])) for r in stats.iter_rows(named=True)}
    median = {int(r["location_id"]): float(r["med"]) for r in stats.iter_rows(named=True)}
    return freq, median, global_median


def to_pandas(df: pl.DataFrame, features: list[str]) -> pd.DataFrame:
    pdf = df.select(features).to_pandas()
    for c in features:
        pdf[c] = pdf[c].astype("int32" if c in CAT_ALL else "float32")
    return pdf


def adversarial_auc(train: pl.DataFrame, test: pl.DataFrame, features: list[str]) -> float:
    tr = train.select(features).sample(n=200_000, seed=42).with_columns(
        pl.lit(0, dtype=pl.Int8).alias("is_test")
    )
    te = test.select(features).sample(n=200_000, seed=42).with_columns(
        pl.lit(1, dtype=pl.Int8).alias("is_test")
    )
    data = pl.concat([tr, te])
    y = data["is_test"].to_numpy()
    pdf = to_pandas(data.drop("is_test"), features)
    x_tr, x_va, y_tr, y_va = train_test_split(
        pdf, y, test_size=0.25, random_state=42, stratify=y
    )
    model = lgb.LGBMClassifier(
        objective="binary", n_estimators=200, learning_rate=0.05, num_leaves=31,
        min_child_samples=100, subsample=0.8, feature_fraction=0.9,
        n_jobs=-1, random_state=42, verbose=-1,
    )
    model.fit(
        x_tr, y_tr, eval_set=[(x_va, y_va)], eval_metric="auc",
        categorical_feature=[c for c in CAT_ALL if c in features],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    return float(roc_auc_score(y_va, model.predict_proba(x_va)[:, 1]))


def cv_ndcg(train: pl.DataFrame, features: list[str]) -> tuple[float, float, float]:
    tr = train.filter(pl.col("day") <= 2)
    va = train.filter(pl.col("day") >= 3)
    y_tr = np.where(tr["target"].to_numpy() == 3, 2, tr["target"].to_numpy()).astype(np.int32)
    y_va = np.where(va["target"].to_numpy() == 3, 2, va["target"].to_numpy()).astype(np.int32)
    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=3, n_estimators=150, learning_rate=0.08,
        num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.9, max_bin=127, n_jobs=-1, random_state=42, verbose=-1,
    )
    model.fit(
        to_pandas(tr, features), y_tr,
        categorical_feature=[c for c in CAT_ALL if c in features],
    )
    proba = model.predict_proba(to_pandas(va, features))
    scores = 1.0 * proba[:, 1] + 3.0 * proba[:, 2]
    tmp = va.with_columns(pl.Series("score", scores))
    vals = []
    for part in (tmp, tmp.filter(pl.col("day") == 3), tmp.filter(pl.col("day") == 4)):
        vals.append(ndcg_at_10(part))
    return tuple(vals)


def main() -> None:
    print("=" * 90)
    print("1. КОНСТАНТНОСТЬ location_id / category ВНУТРИ search_id")
    print("=" * 90)
    uniq = (
        pl.scan_parquet(TRAIN)
        .group_by("search_id")
        .agg(pl.col("location_id").n_unique().alias("loc_n"),
             pl.col("category").n_unique().alias("cat_n"))
        .select(
            pl.len().alias("searches"),
            (pl.col("loc_n") > 1).mean().alias("loc_gt1"),
            (pl.col("cat_n") > 1).mean().alias("cat_gt1"),
            pl.col("loc_n").max().alias("loc_max"),
            pl.col("cat_n").max().alias("cat_max"),
        )
        .collect(engine="streaming")
    ).row(0, named=True)
    print(f"выдач: {uniq['searches']:,}")
    print(f"доля с >1 location_id: {uniq['loc_gt1']:.4%} (max уникальных={uniq['loc_max']})")
    print(f"доля с >1 category:    {uniq['cat_gt1']:.4%} (max уникальных={uniq['cat_max']})")

    print("\n" + "=" * 90)
    print("2. ВАРИАНТЫ ФИЧ: ADVERSARIAL AUC И VAL NDCG@10")
    print("=" * 90)
    t0 = time.perf_counter()
    loc_stats = loc_statistics()
    train = build(TRAIN, loc_stats)
    test = build(TEST, loc_stats)
    print(f"фичи построены за {time.perf_counter() - t0:.1f} c; train={train.height:,}, "
          f"test={test.height:,}")

    print(f"\n{'variant':<24} {'n_feat':>7} {'adv_auc':>9} {'all':>9} {'day3':>9} {'day4':>9}")
    for name, features in VARIANTS.items():
        auc = adversarial_auc(train, test, features)
        all_, d3, d4 = cv_ndcg(train, features)
        print(f"{name:<24} {len(features):>7} {auc:>9.5f} {all_:>9.6f} {d3:>9.6f} {d4:>9.6f}")


if __name__ == "__main__":
    main()
