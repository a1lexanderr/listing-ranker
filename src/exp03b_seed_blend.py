"""exp03b: сид-усреднение с ФИКСИРОВАННЫМ числом деревьев + бленд v5_121/v5_108.

Early stopping по сидам даёт best_iter 123..309 и портит среднее. Здесь фиксируем
n_estimators (best_iter сингл-сида * 1.1), усредняем z-score внутри search_id,
затем пробуем бленд двух наборов фич.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from metrics import ndcg_at_10
from exp02_text_features import NEW_FEATURES, CACHE_TRAIN, positive_grouped, to_pandas
from exp02d_embeddings import EMB_FEATURES, V5_TRAIN
from exp03_tuning import PRUNE, zscore_within, SEED

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = {
    "v5_121": dict(num_leaves=31, min_child_samples=400, colsample_bytree=0.8,
                   reg_lambda=5.0, truncation=10, lr=0.03),
    "v5_108": dict(num_leaves=48, min_child_samples=400, colsample_bytree=0.6,
                   reg_lambda=5.0, truncation=10, lr=0.03),
}
N_TREES = {"v5_121": 360, "v5_108": 230}
N_SEEDS = 5


def header(t: str) -> None:
    print(f"\n{'=' * 90}\n{t}\n{'=' * 90}")


def train_fixed(sd, params, n_estimators, seed):
    model = lgb.LGBMRanker(
        objective="rank_xendcg", n_estimators=n_estimators,
        learning_rate=params["lr"], num_leaves=params["num_leaves"],
        min_child_samples=params["min_child_samples"],
        colsample_bytree=params["colsample_bytree"], reg_lambda=params["reg_lambda"],
        subsample=0.8, subsample_freq=1, max_bin=127, label_gain=[0, 1, 2, 3],
        lambdarank_truncation_level=params["truncation"],
        metric="ndcg", eval_at=[10], n_jobs=-1, random_state=seed, verbose=-1,
    )
    t0 = time.perf_counter()
    model.fit(sd.x_tr, sd.y_tr, group=sd.g_tr,
              categorical_feature=["category_code"])
    scores = model.predict(sd.x_va)
    return scores, time.perf_counter() - t0


def eval_scores(sd, scores):
    tmp = sd.va_metric.with_columns(pl.Series("score", np.asarray(scores, np.float64)))
    return {"all": ndcg_at_10(tmp), "day3": ndcg_at_10(tmp.filter(pl.col("day") == 3)),
            "day4": ndcg_at_10(tmp.filter(pl.col("day") == 4))}


def main() -> None:
    header("0. ДАННЫЕ")
    df = pl.read_parquet(V5_TRAIN)
    base = [c for c in pl.read_parquet(CACHE_TRAIN, n_rows=1).columns
            if c not in ("search_id", "item_id", "day", "target")]
    all_feats = base + NEW_FEATURES + EMB_FEATURES
    FEATS = {"v5_121": all_feats, "v5_108": [f for f in all_feats if f not in PRUNE]}

    tr = df.filter(pl.col("day") <= 2)
    va = df.filter(pl.col("day") >= 3)
    va_metric, _ = positive_grouped(va)

    zs_by_set = {}
    for name, feats in FEATS.items():
        header(f"1. {name}: {N_SEEDS} сидов, n_estimators={N_TREES[name]}")
        sd = type("SD", (), {})()
        sd.tr_pos, sd.g_tr = positive_grouped(tr)
        sd.va_metric, sd.g_va = va_metric, None
        sd.x_tr = to_pandas(sd.tr_pos, feats)
        sd.y_tr = sd.tr_pos["target"].to_numpy().astype(np.int32)
        sd.x_va = to_pandas(sd.va_metric, feats)
        zs = []
        for s in range(N_SEEDS):
            scores, secs = train_fixed(sd, CONFIGS[name], N_TREES[name], SEED + s)
            zs.append(zscore_within(sd.va_metric, scores))
            ev = eval_scores(sd, scores)
            print(f"  seed {SEED + s}: all={ev['all']:.6f} d3={ev['day3']:.6f} "
                  f"d4={ev['day4']:.6f} ({secs:.0f}s)")
        zavg = zscore_within(sd.va_metric, np.mean(zs, axis=0))
        ev = eval_scores(sd, zavg)
        print(f"  Z-AVG: all={ev['all']:.6f} day3={ev['day3']:.6f} day4={ev['day4']:.6f}")
        zs_by_set[name] = zavg
        del sd, zs

    header("2. БЛЕНД v5_121 + v5_108 (z-score)")
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        z = w * zs_by_set["v5_121"] + (1 - w) * zs_by_set["v5_108"]
        ev = eval_scores(type("SD", (), {"va_metric": va_metric})(), z)
        print(f"  w_121={w:.2f}: all={ev['all']:.6f} d3={ev['day3']:.6f} d4={ev['day4']:.6f}")


if __name__ == "__main__":
    main()
