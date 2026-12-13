"""Лёгкий EDA для задачи ранжирования объявлений.

Конвертирует train/test в parquet, печатает компактные сводки и считает
бейзлайн NDCG@10 по сортировке на pctr. Графики сохраняются в plots/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PLOTS = ROOT / "plots"
TRAIN_CSV = ROOT / "train.csv.gz"
TEST_CSV = ROOT / "test.csv.gz"
TRAIN_PARQUET = DATA / "train.parquet"
TEST_PARQUET = DATA / "test.parquet"

QUANTILES = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
CUTOFF = 10

BASE_SCHEMA = {
    "search_id": pl.String,
    "item_id": pl.String,
    "day": pl.Int16,
    "pctr": pl.Float32,
    "price": pl.Float64,
    "item_age_days": pl.Float32,
    "category": pl.Int32,
    "location_id": pl.Int32,
    "query": pl.String,
    "title": pl.String,
    "user_known": pl.Int8,
    "user_history_present": pl.Int8,
    "user_views_7d": pl.Int32,
    "user_item_views_7d": pl.Int32,
    "user_logcat_views_7d": pl.Int32,
    "user_item_hours_since_view": pl.Float32,
    "user_logcat_view_share_7d": pl.Float32,
    "user_logcat_hours_since_view": pl.Float32,
    "user_logcat_median_view_price_7d": pl.Float64,
    "price_vs_user_logcat_median_7d": pl.Float32,
}


def fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def header(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def convert(src: Path, dst: Path, schema: dict[str, pl.DataType]) -> None:
    DATA.mkdir(exist_ok=True)
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        print(f"[skip] {dst.name} уже актуален ({dst.stat().st_size / 1e6:.1f} MB)")
        return
    started = time.perf_counter()
    lf = pl.scan_csv(src, schema=schema, try_parse_dates=False)
    lf.sink_parquet(dst, compression="zstd", statistics=True)
    print(
        f"[ok] {src.name} ({src.stat().st_size / 1e6:.1f} MB) -> "
        f"{dst.name} ({dst.stat().st_size / 1e6:.1f} MB) за {time.perf_counter() - started:.1f} c"
    )


def scan(path: Path) -> pl.LazyFrame:
    return pl.scan_parquet(path)


def print_schema_and_rows() -> None:
    header("СХЕМА, РАЗМЕРЫ, ПРОПУСКИ")
    for name, path in (("train", TRAIN_PARQUET), ("test", TEST_PARQUET)):
        lf = scan(path)
        schema = lf.collect_schema()
        rows = lf.select(pl.len()).collect(engine="streaming").item()
        nulls = lf.select([pl.all().null_count()]).collect(engine="streaming").row(0, named=True)
        print(f"\n--- {name}: {rows:,} строк, {len(schema)} колонок ---")
        for col, dtype in schema.items():
            print(f"  {col:<34} {str(dtype):<10} nulls={nulls[col]:,}")


def numeric_summary(path: Path, label: str) -> None:
    header(f"ЧИСЛОВЫЕ ФИЧИ — {label}")
    lf = scan(path)
    schema = lf.collect_schema()
    numeric = [
        c for c, t in schema.items()
        if t.is_numeric() and c not in {"target"}
    ]
    exprs: list[pl.Expr] = []
    for col in numeric:
        exprs += [
            pl.col(col).min().alias(f"{col}|min"),
            pl.col(col).max().alias(f"{col}|max"),
            pl.col(col).mean().alias(f"{col}|mean"),
        ]
        exprs += [pl.col(col).quantile(q).alias(f"{col}|q{q}") for q in QUANTILES]
    row = lf.select(exprs).collect(engine="streaming").row(0, named=True)

    print(f"{'feature':<34} {'min':>9} {'q01':>9} {'q05':>9} {'q25':>9} "
          f"{'q50':>9} {'q75':>9} {'q95':>9} {'q99':>9} {'max':>9} {'mean':>9}")
    for col in numeric:
        values = [row[f"{col}|min"]] + [row[f"{col}|q{q}"] for q in QUANTILES] + [
            row[f"{col}|max"], row[f"{col}|mean"]
        ]
        print(f"{col:<34} " + " ".join(f"{fmt(v):>9}" for v in values))


def print_head(path: Path, label: str) -> None:
    header(f"ПЕРВЫЕ 5 СТРОК — {label}")
    pl.Config.set_tbl_rows(5)
    pl.Config.set_tbl_cols(30)
    pl.Config.set_tbl_width_chars(240)
    pl.Config.set_fmt_str_lengths(28)
    print(scan(path).head(5).collect(engine="streaming"))


def day_profile(path: Path, label: str) -> pl.DataFrame:
    return (
        scan(path)
        .group_by("day")
        .agg(pl.len().alias("rows"))
        .sort("day")
        .collect(engine="streaming")
    )


def print_time_slice() -> None:
    header("ВРЕМЕННОЙ СРЕЗ")
    train_days = day_profile(TRAIN_PARQUET, "train")
    test_days = day_profile(TEST_PARQUET, "test")
    all_days = sorted(set(train_days["day"].to_list()) | set(test_days["day"].to_list()))
    tr = dict(zip(train_days["day"].to_list(), train_days["rows"].to_list()))
    te = dict(zip(test_days["day"].to_list(), test_days["rows"].to_list()))
    print(f"train: дни {train_days['day'].min()}..{train_days['day'].max()} "
          f"({train_days.height} уник. дней)")
    print(f"test:  дни {test_days['day'].min()}..{test_days['day'].max()} "
          f"({test_days.height} уник. дней)")
    print(f"пересечение дней: {sorted(set(tr) & set(te))}")
    print(f"\n{'day':>5} {'train_rows':>12} {'test_rows':>12}")
    for day in all_days:
        print(f"{day:>5} {tr.get(day, 0):>12,} {te.get(day, 0):>12,}")


def id_overlap() -> None:
    header("ПЕРЕСЕЧЕНИЕ ID МЕЖДУ TRAIN И TEST")
    train = scan(TRAIN_PARQUET)
    test = scan(TEST_PARQUET)

    for col in ("search_id", "item_id"):
        tr = train.select(col).unique()
        te = test.select(col).unique()
        tr_n = tr.select(pl.len()).collect(engine="streaming").item()
        te_n = te.select(pl.len()).collect(engine="streaming").item()
        common = (
            tr.join(te, on=col, how="inner")
            .select(pl.len())
            .collect(engine="streaming")
            .item()
        )
        print(
            f"{col:<10} train={tr_n:,} test={te_n:,} common={common:,} "
            f"| {common / te_n:.3%} test, {common / tr_n:.3%} train"
        )

    tr_pairs = train.select(["search_id", "item_id"]).unique()
    te_pairs = test.select(["search_id", "item_id"]).unique()
    tr_n = tr_pairs.select(pl.len()).collect(engine="streaming").item()
    te_n = te_pairs.select(pl.len()).collect(engine="streaming").item()
    common = (
        tr_pairs.join(te_pairs, on=["search_id", "item_id"], how="inner")
        .select(pl.len())
        .collect(engine="streaming")
        .item()
    )
    print(
        f"{'pair':<10} train={tr_n:,} test={te_n:,} common={common:,} "
        f"| {common / te_n:.3%} test, {common / tr_n:.3%} train"
    )


def target_and_lengths() -> None:
    header("TARGET И ДЛИНА ВЫДАЧИ (train)")
    train = scan(TRAIN_PARQUET)

    counts = (
        train.group_by("target")
        .agg(pl.len().alias("rows"))
        .sort("target")
        .collect(engine="streaming")
    )
    total = counts["rows"].sum()
    print("target distribution:")
    for t, n in zip(counts["target"].to_list(), counts["rows"].to_list()):
        print(f"  target={t}: {n:>10,}  ({n / total:.3%})")

    per_search = (
        train.group_by("search_id")
        .agg(
            pl.len().alias("n"),
            (pl.col("target") > 0).any().alias("has_action"),
            pl.col("target").sum().alias("target_sum"),
        )
        .collect(engine="streaming")
    )
    searches = per_search.height
    pos = per_search["has_action"].sum()
    print(f"\nsearch_id всего: {searches:,}")
    print(f"search_id с хотя бы одним target>0: {pos:,} ({pos / searches:.3%})")
    print(f"target_sum: mean={per_search['target_sum'].mean():.4g}, "
          f"max={per_search['target_sum'].max()}")

    lens = per_search["n"]
    print("\nдлина выдачи (объявлений на search_id):")
    stats = {
        "mean": lens.mean(),
        "min": lens.min(),
        "q10": lens.quantile(0.10),
        "q25": lens.quantile(0.25),
        "q50": lens.quantile(0.50),
        "q75": lens.quantile(0.75),
        "q90": lens.quantile(0.90),
        "q95": lens.quantile(0.95),
        "q99": lens.quantile(0.99),
        "max": lens.max(),
    }
    print("  " + "  ".join(f"{k}={fmt(v)}" for k, v in stats.items()))
    buckets = [("1", 1, 1), ("2-3", 2, 3), ("4-5", 4, 5), ("6-10", 6, 10),
               ("11-20", 11, 20), ("21-50", 21, 50), (">50", 51, 10**9)]
    print("  buckets: " + "  ".join(
        f"{label}:{per_search.filter((pl.col('n') >= lo) & (pl.col('n') <= hi)).height / searches:.2%}"
        for label, lo, hi in buckets
    ))

    header("ДЛИНА ВЫДАЧИ (test)")
    test_per_search = (
        scan(TEST_PARQUET)
        .group_by("search_id")
        .agg(pl.len().alias("n"))
        .collect(engine="streaming")
    )
    tl = test_per_search["n"]
    print(f"search_id: {test_per_search.height:,}; "
          f"mean={tl.mean():.4g}; q25={tl.quantile(0.25)}; q50={tl.quantile(0.50)}; "
          f"q75={tl.quantile(0.75)}; q95={tl.quantile(0.95)}; max={tl.max()}")


def per_query_ndcg(df: pl.DataFrame) -> pl.DataFrame:
    """NDCG@10 по pctr для одного среза. Возвращает search_id, dcg, idcg."""
    df = df.filter(pl.col("pctr").is_not_null())
    df = df.with_columns(pl.col("target").max().over("search_id").alias("_max_target"))
    df = df.filter(pl.col("_max_target") > 0)
    if df.height == 0:
        return pl.DataFrame(schema={"search_id": pl.String, "dcg": pl.Float64, "idcg": pl.Float64})

    def dcg(frame: pl.DataFrame, order: list[str], desc: list[bool]) -> pl.DataFrame:
        ranked = (
            frame.sort(order, descending=desc, nulls_last=True)
            .with_columns(pl.col("search_id").cum_count().over("search_id").alias("pos"))
            .filter(pl.col("pos") <= CUTOFF)
            .with_columns(
                (pl.col("target").cast(pl.Float64) / (pl.col("pos") + 1).log(2)).alias("contrib")
            )
        )
        return ranked.group_by("search_id").agg(pl.col("contrib").sum().alias("dcg"))

    pred = dcg(df, ["search_id", "pctr", "item_id"], [False, True, False])
    ideal = dcg(df, ["search_id", "target", "item_id"], [False, True, False]).rename(
        {"dcg": "idcg"}
    )
    return pred.join(ideal, on="search_id", how="inner").filter(pl.col("idcg") > 0)


def print_baseline_ndcg() -> None:
    header("БЕЙЗЛАЙН NDCG@10 (сортировка по pctr, tie-break item_id)")
    train = scan(TRAIN_PARQUET)
    days = [
        d for d in train.select("day").unique().sort("day").collect(engine="streaming")["day"].to_list()
    ]
    parts: list[pl.DataFrame] = []
    day_rows: list[tuple[int, int, float]] = []
    for day in days:
        df = (
            train.filter(pl.col("day") == day)
            .select(["search_id", "item_id", "pctr", "target"])
            .collect(engine="streaming")
        )
        q = per_query_ndcg(df)
        parts.append(q)
        ndcg = (q["dcg"] / q["idcg"]).mean() if q.height else float("nan")
        day_rows.append((day, q.height, ndcg))

    allq = pl.concat(parts)
    overall = (allq["dcg"] / allq["idcg"]).mean()
    print(f"всего выдач с действием: {allq.height:,}")
    print(f"NDCG@10 (весь train): {overall:.6f}")
    print(f"\n{'day':>5} {'searches_with_action':>22} {'ndcg@10':>10}")
    for day, n, ndcg in day_rows:
        print(f"{day:>5} {n:>22,} {ndcg:>10.6f}")

    last_days = set(days[-3:])
    parts_last = [
        p for d, p in zip(days, parts) if d in last_days
    ]
    if parts_last:
        lastq = pl.concat(parts_last)
        print(f"\nNDCG@10 (последние 3 дня, дни {sorted(last_days)}): "
              f"{(lastq['dcg'] / lastq['idcg']).mean():.6f}")
    lastq1 = parts[-1]
    print(f"NDCG@10 (последний день, day={days[-1]}): "
          f"{(lastq1['dcg'] / lastq1['idcg']).mean():.6f}")


def make_plots() -> None:
    header("ГРАФИКИ")
    PLOTS.mkdir(exist_ok=True)
    train = scan(TRAIN_PARQUET)
    test = scan(TEST_PARQUET)

    # 1. target distribution
    counts = (
        train.group_by("target").agg(pl.len().alias("rows")).sort("target")
        .collect(engine="streaming")
    )
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar([str(t) for t in counts["target"].to_list()], counts["rows"].to_list(),
           color="#4c72b0")
    ax.set_xlabel("target")
    ax.set_ylabel("rows")
    ax.set_title("Train: target distribution")
    fig.tight_layout()
    fig.savefig(PLOTS / "target_distribution.png")
    plt.close(fig)

    # 2. search length distribution (train)
    lens = (
        train.group_by("search_id").agg(pl.len().alias("n"))
        .select("n").collect(engine="streaming")["n"].to_numpy()
    )
    clip = int(np.quantile(lens, 0.99))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(np.clip(lens, 0, clip), bins=min(60, max(10, clip)), color="#55a868")
    ax.set_yscale("log")
    ax.set_xlabel(f"ads per search_id (clipped at q99={clip})")
    ax.set_ylabel("searches (log)")
    ax.set_title("Train: search length distribution")
    fig.tight_layout()
    fig.savefig(PLOTS / "search_length_hist.png")
    plt.close(fig)

    # 3. day counts train vs test
    tr = day_profile(TRAIN_PARQUET, "train")
    te = day_profile(TEST_PARQUET, "test")
    trd = dict(zip(tr["day"].to_list(), tr["rows"].to_list()))
    ted = dict(zip(te["day"].to_list(), te["rows"].to_list()))
    days = sorted(set(trd) | set(ted))
    x = np.arange(len(days))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(x - 0.2, [trd.get(d, 0) for d in days], width=0.4, label="train")
    ax.bar(x + 0.2, [ted.get(d, 0) for d in days], width=0.4, label="test")
    ax.set_xticks(x, [str(d) for d in days])
    ax.set_xlabel("day")
    ax.set_ylabel("rows")
    ax.set_title("Rows per day: train vs test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "day_counts.png")
    plt.close(fig)

    # 4. pctr distribution
    trp = train.select("pctr").drop_nulls().collect(engine="streaming")["pctr"].to_numpy()
    tep = test.select("pctr").drop_nulls().collect(engine="streaming")["pctr"].to_numpy()
    hi = float(np.quantile(np.concatenate([trp, tep]), 0.999))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bins = np.linspace(0, hi, 60)
    ax.hist(np.clip(trp, 0, hi), bins=bins, alpha=0.6, label="train", density=True)
    ax.hist(np.clip(tep, 0, hi), bins=bins, alpha=0.6, label="test", density=True)
    ax.set_xlabel(f"pctr (clipped at q99.9={hi:.3f})")
    ax.set_ylabel("density")
    ax.set_title("pctr distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "pctr_hist.png")
    plt.close(fig)

    print("сохранено: " + ", ".join(p.name for p in sorted(PLOTS.glob("*.png"))))


def main() -> None:
    started = time.perf_counter()
    convert(TRAIN_CSV, TRAIN_PARQUET, {**BASE_SCHEMA, "target": pl.Int8})
    convert(TEST_CSV, TEST_PARQUET, BASE_SCHEMA)

    print_schema_and_rows()
    print_head(TRAIN_PARQUET, "train")
    print_head(TEST_PARQUET, "test")
    numeric_summary(TRAIN_PARQUET, "train")
    numeric_summary(TEST_PARQUET, "test")
    print_time_slice()
    id_overlap()
    target_and_lengths()
    print_baseline_ndcg()
    make_plots()

    print(f"\nГотово за {time.perf_counter() - started:.1f} c")


if __name__ == "__main__":
    main()
