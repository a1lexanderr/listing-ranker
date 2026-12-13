"""exp05b: третье подмножество фич (v5_114 = 121 без 7 эмбеддингов) в LGBM-семействе.

Усреднение по подмножествам фич (121 + 108) на val дало +0.0005 над лучшим одиночным
и хорошо перенеслось на LB. Проверяем, добавляет ли третье подмножество ещё немного.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from metrics import ndcg_at_10
from exp02_text_features import CACHE_TRAIN, NEW_FEATURES, positive_grouped, to_pandas
from exp02d_embeddings import EMB_FEATURES, V5_TRAIN
from exp03_tuning import PRUNE, SEED, zscore_within
from exp03b_seed_blend import CONFIGS, N_TREES

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "data" / "exp04_scores"
OUT = ROOT / "data" / "exp05_scores"
OUT.mkdir(exist_ok=True)


def header(t: str) -> None:
    print(f"\n{'=' * 92}\n{t}\n{'=' * 92}")


def evaluate(frame: pl.DataFrame, scores) -> dict:
    tmp = frame.with_columns(pl.Series("score", np.asarray(scores, dtype=np.float64)))
    return {"all": ndcg_at_10(tmp),
            "day3": ndcg_at_10(tmp.filter(pl.col("day") == 3)),
            "day4": ndcg_at_10(tmp.filter(pl.col("day") == 4))}


def main() -> None:
    base = [c for c in pl.read_parquet(CACHE_TRAIN, n_rows=1).columns
            if c not in ("search_id", "item_id", "day", "target")]
    all_feats = base + NEW_FEATURES + EMB_FEATURES
    feats = [f for f in all_feats if f not in EMB_FEATURES]
    print(f"v5_114: {len(feats)} фич")

    df = pl.read_parquet(V5_TRAIN)
    tr_pos, g_tr = positive_grouped(df.filter(pl.col("day") <= 2))
    va, _ = positive_grouped(df.filter(pl.col("day") >= 3))
    y_tr = tr_pos["target"].to_numpy().astype(np.int32)
    y_va = va["target"].to_numpy().astype(np.int32)
    x_tr = to_pandas(tr_pos, feats)
    x_va = to_pandas(va, feats)
    del df

    cfg = CONFIGS["v5_121"]

    def make(n, seed):
        return lgb.LGBMRanker(
            objective="rank_xendcg", n_estimators=n, learning_rate=cfg["lr"],
            num_leaves=cfg["num_leaves"], min_child_samples=cfg["min_child_samples"],
            colsample_bytree=cfg["colsample_bytree"], reg_lambda=cfg["reg_lambda"],
            subsample=0.8, subsample_freq=1, max_bin=127, label_gain=[0, 1, 2, 3],
            lambdarank_truncation_level=cfg["truncation"], metric="ndcg", eval_at=[10],
            n_jobs=-1, random_state=seed, verbose=-1)

    header("1. best_iter на сиде 42")
    va_groups = (va.group_by("search_id", maintain_order=True).agg(pl.len())["len"].to_numpy())
    m = make(1200, SEED)
    t0 = time.perf_counter()
    m.fit(x_tr, y_tr, group=g_tr, eval_set=[(x_va, y_va)], eval_group=[va_groups],
          categorical_feature=["category_code"],
          callbacks=[lgb.early_stopping(40, first_metric_only=True, verbose=False)])
    best = int(m.best_iteration_ or 1200)
    ev = evaluate(va, m.predict(x_va))
    print(f"  best={best} ({time.perf_counter() - t0:.0f}s): all={ev['all']:.6f} "
          f"d3={ev['day3']:.6f} d4={ev['day4']:.6f}")

    header(f"2. {5} сидов, n_estimators={int(best * 1.1)}")
    zs = []
    for s in range(5):
        mm = make(int(best * 1.1), SEED + s)
        t0 = time.perf_counter()
        mm.fit(x_tr, y_tr, group=g_tr, categorical_feature=["category_code"])
        zs.append(zscore_within(va, mm.predict(x_va)))
        print(f"  seed {SEED + s}: {time.perf_counter() - t0:.0f}s")
    z114 = np.mean(zs, axis=0)
    ev = evaluate(va, z114)
    print(f"  Z-AVG v5_114: all={ev['all']:.6f} d3={ev['day3']:.6f} d4={ev['day4']:.6f}")
    np.save(OUT / "lgbm_rank_v5_114.npy", z114)

    header("3. БЛЕНД v5_121 + v5_108 + v5_114")
    z121 = np.load(SCORES / "lgbm_rank_v5_121.npy")
    z108 = np.load(SCORES / "lgbm_rank_v5_108.npy")
    z121 = zscore_within(va, z121)
    z108 = zscore_within(va, z108)
    cur = 0.5 * z121 + 0.5 * z108
    ev_cur = evaluate(va, cur)
    print(f"  база 50/50 (121+108): all={ev_cur['all']:.6f} d3={ev_cur['day3']:.6f} "
          f"d4={ev_cur['day4']:.6f}")
    for w in (0.1, 0.2, 0.25, 0.3, 0.4):
        s = (1 - w) * cur + w * z114
        ev = evaluate(va, s)
        print(f"  w_114={w:.2f}: all={ev['all']:.6f} d3={ev['day3']:.6f} d4={ev['day4']:.6f} "
              f"Δall={ev['all'] - ev_cur['all']:+.6f} Δd3={ev['day3'] - ev_cur['day3']:+.6f} "
              f"Δd4={ev['day4'] - ev_cur['day4']:+.6f}")


if __name__ == "__main__":
    main()
