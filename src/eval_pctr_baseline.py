"""Абсолютный бейзлайн S_pctr: сортировка по убыванию pctr.

Считает NDCG@10 на train (в целом, по дням и на сплите days 0..2 / 3..4),
плюс справочные метрики: доля выдач, где top-1 по pctr имеет target>0,
средний target на первой позиции и т.п.
"""
from __future__ import annotations

import sys

import polars as pl

from metrics import CUTOFF, ndcg_at_10, ndcg_details

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TRAIN = "data/train.parquet"


def load() -> pl.DataFrame:
    return (
        pl.scan_parquet(TRAIN)
        .select(["search_id", "item_id", "day", "pctr", "target"])
        .collect(engine="streaming")
    )


def main() -> None:
    df = load()
    n_searches = df["search_id"].n_unique()
    pos_searches = (
        df.filter(pl.col("target") > 0)["search_id"].n_unique()
    )
    print(f"строк: {df.height:,}; выдач: {n_searches:,}; "
          f"выдач с действием: {pos_searches:,} ({pos_searches / n_searches:.2%})")
    print(f"доля строк с target>0: {(df['target'] > 0).mean():.4%}; "
          f"mean target: {df['target'].mean():.4f}")

    # 1. NDCG@10 в целом и по дням
    print("\n--- NDCG@10, pctr (все дни) ---")
    overall = ndcg_at_10(df, score_col="pctr")
    print(f"all: {overall:.6f}  (выдач в метрике: {ndcg_details(df, 'pctr').height:,})")

    by_day = (
        df.partition_by("day", as_dict=True)
        .items()
    )
    print(f"\n{'day':>3} {'ndcg@10':>10} {'searches':>10} {'mean_target':>12} {'pos_rate':>9}")
    rows = []
    for key, part in sorted(by_day, key=lambda kv: kv[0]):
        day = key[0]
        det = ndcg_details(part, score_col="pctr")
        value = float(det["ndcg"].mean()) if det.height else float("nan")
        rows.append((day, value, det.height,
                     float(part["target"].mean()),
                     float((part["target"] > 0).mean())))
    for day, value, n, mt, pr in rows:
        print(f"{day:>3} {value:>10.6f} {n:>10,} {mt:>12.5f} {pr:>9.3%}")

    # 2. Сплит как в baseline_lgbm.py: train days 0..2, val days 3..4
    print("\n--- NDCG@10, pctr: сплит 0..2 / 3..4 ---")
    for name, part in [
        ("days 0..2", df.filter(pl.col("day") <= 2)),
        ("days 3..4", df.filter(pl.col("day") >= 3)),
    ]:
        det = ndcg_details(part, score_col="pctr")
        print(f"{name}: {float(det['ndcg'].mean()):.6f}  (выдач: {det.height:,})")

    # 3. Справочно: качество верхушки выдачи
    top1 = (
        df.with_columns(
            pl.col("pctr").rank("ordinal", descending=True).over("search_id").alias("_r")
        )
        .filter(pl.col("_r") <= CUTOFF)
        .group_by("search_id")
        .agg(
            pl.col("target").sum().over("search_id").first().alias("_t_sum"),
            pl.col("target").filter(pl.col("_r") == 1).mean().alias("t_top1"),
            pl.col("target").filter(pl.col("_r") <= 1).sum().alias("s_top1"),
        )
        .filter(pl.col("_t_sum") > 0)
    )
    print("\n--- справочно (выдачи с действием) ---")
    print(f"доля выдач, где top-1 по pctr имеет target>0: "
          f"{(top1['s_top1'] > 0).mean():.3%}")
    print(f"средний target на позиции 1: {top1['t_top1'].mean():.4f}")

    # 4. Тай-брейки: насколько часто pctr совпадает внутри выдачи
    tie = (
        df.with_columns(
            (pl.col("pctr").is_duplicated().over("search_id")).alias("_dup")
        )
        .filter(pl.col("_dup"))
        .height
    )
    print(f"\nстрок с дублирующимся pctr внутри выдачи: {tie:,} ({tie / df.height:.2%})")


if __name__ == "__main__":
    main()