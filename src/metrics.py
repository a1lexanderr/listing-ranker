"""Метрики ранжирования для задачи.

NDCG@10:
    gain(pos) = target / log2(pos + 1), pos от 1;
    учитываются только первые 10 позиций;
    при равном score выше объявление с лексикографически меньшим item_id;
    идеальная выдача — сортировка по target по убыванию;
    итог — среднее по search_id, где sum(target) > 0.
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl

CUTOFF = 10


def _prepare(
    df: pl.DataFrame,
    score_col: str,
    search_col: str,
    item_col: str,
    target_col: str,
) -> pl.DataFrame:
    for col in (search_col, item_col, target_col, score_col):
        if col not in df.columns:
            raise KeyError(f"нет колонки {col!r}")
    return df.select([search_col, item_col, target_col, score_col]).filter(
        pl.col(search_col).is_not_null()
        & pl.col(item_col).is_not_null()
        & pl.col(target_col).is_not_null()
        & pl.col(score_col).is_not_null()
    )


def _dcg(
    df: pl.DataFrame,
    order: list[str],
    descending: list[bool],
    search_col: str,
    target_col: str,
    alias: str,
) -> pl.DataFrame:
    ranked = (
        df.sort(order, descending=descending, nulls_last=True)
        .with_columns(pl.col(search_col).cum_count().over(search_col).alias("_pos"))
        .filter(pl.col("_pos") <= CUTOFF)
        .with_columns(
            (pl.col(target_col).cast(pl.Float64) / (pl.col("_pos") + 1).log(2)).alias("_contrib")
        )
    )
    return ranked.group_by(search_col).agg(pl.col("_contrib").sum().alias(alias))


def ndcg_details(
    df: pl.DataFrame,
    score_col: str = "score",
    search_col: str = "search_id",
    item_col: str = "item_id",
    target_col: str = "target",
) -> pl.DataFrame:
    """Вернуть search_id и ndcg для каждой выдачи, где sum(target) > 0."""
    d = _prepare(df, score_col, search_col, item_col, target_col)
    d = d.with_columns(pl.col(target_col).sum().over(search_col).alias("_target_sum"))
    d = d.filter(pl.col("_target_sum") > 0)
    if d.height == 0:
        return pl.DataFrame(
            schema={search_col: pl.String, "ndcg": pl.Float64}
        )

    pred = _dcg(
        d, [search_col, score_col, item_col], [False, True, False],
        search_col, target_col, "dcg",
    )
    ideal = _dcg(
        d, [search_col, target_col, item_col], [False, True, False],
        search_col, target_col, "idcg",
    )
    return (
        pred.join(ideal, on=search_col, how="inner")
        .filter(pl.col("idcg") > 0)
        .with_columns((pl.col("dcg") / pl.col("idcg")).alias("ndcg"))
        .select([search_col, "ndcg"])
        .sort(search_col)
    )


def ndcg_at_10(
    df: pl.DataFrame,
    score_col: str = "score",
    search_col: str = "search_id",
    item_col: str = "item_id",
    target_col: str = "target",
) -> float:
    """Средний NDCG@10 по выдачам с sum(target) > 0."""
    details = ndcg_details(df, score_col, search_col, item_col, target_col)
    if details.height == 0:
        return math.nan
    return float(details["ndcg"].mean())


class FastNDCGAt10:
    """Быстрый NDCG@10 по фиксированному набору групп (numpy, без tie-break).

    Нужен для early stopping там, где метрика считается на каждой итерации
    (LightGBMRegressor feval). На реальных score отдаёт то же значение, что и
    polars-метрика; расхождение возможно только на точных ничьих.
    """

    def __init__(self, y, groups, k: int = CUTOFF):
        self.k = k
        self.y = np.asarray(y, dtype=np.float64)
        groups = np.asarray(groups, dtype=np.int64)
        self.n = len(groups)
        self.maxlen = int(groups.max())
        self.idx = np.full((self.n, self.maxlen), -1, dtype=np.int32)
        starts = np.zeros(self.n, dtype=np.int64)
        np.cumsum(groups[:-1], out=starts[1:])
        for i in range(self.n):
            g = int(groups[i])
            self.idx[i, :g] = np.arange(starts[i], starts[i] + g, dtype=np.int32)
        self.valid = self.idx >= 0
        self.w = 1.0 / np.log2(np.arange(2, k + 2))
        padded = np.zeros((self.n, self.maxlen), dtype=np.float64)
        padded[self.valid] = self.y[self.idx[self.valid]]
        ideal = -np.sort(-padded, axis=1)[:, :k]
        self.idcg = ideal @ self.w
        self.mask = self.idcg > 0

    def __call__(self, preds) -> float:
        s = np.full((self.n, self.maxlen), -np.inf, dtype=np.float64)
        s[self.valid] = np.asarray(preds, dtype=np.float64)[self.idx[self.valid]]
        order = np.argsort(-s, axis=1, kind="stable")[:, : self.k]
        rows = np.arange(self.n)[:, None]
        flat = self.idx[rows, order]
        yy = np.where(flat >= 0, self.y[np.clip(flat, 0, None)], 0.0)
        dcg = yy @ self.w
        return float((dcg[self.mask] / self.idcg[self.mask]).mean())


def ndcg_at_10_by(
    df: pl.DataFrame,
    by: str,
    score_col: str = "score",
    search_col: str = "search_id",
    item_col: str = "item_id",
    target_col: str = "target",
) -> pl.DataFrame:
    """NDCG@10 по группам (например, по day)."""
    rows = []
    for key, part in df.partition_by(by, maintain_order=True, as_dict=True).items():
        value = ndcg_at_10(part, score_col, search_col, item_col, target_col)
        rows.append({by: key[0] if isinstance(key, tuple) else key,
                     "ndcg": value, "searches": ndcg_details(
                         part, score_col, search_col, item_col, target_col
                     ).height})
    return pl.DataFrame(rows).sort(by)
