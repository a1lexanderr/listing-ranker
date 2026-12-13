"""exp05: recency-веса и контакт-модель для LGBM ranker.

1. recency: вес строки = exp(-alpha * (последний_день_train - day)).
   Проверка на двух сплитах: 0-2->3-4 (основной) и 0-3->4 (ближе к test).
2. contact: отдельная модель на target==3, z-бленд с основным ранкером.
   Основной ранкер берётся из кэша exp04 (5 сидов, v5_121/v5_108).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from metrics import FastNDCGAt10, ndcg_at_10
from exp02_text_features import CACHE_TRAIN, NEW_FEATURES, positive_grouped, to_pandas
from exp02d_embeddings import EMB_FEATURES, V5_TRAIN
from exp03_tuning import PRUNE, SEED, zscore_within
from exp03b_seed_blend import CONFIGS, N_TREES

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
SCORES_DIR = ROOT / "data" / "exp04_scores"
VAL_KEYS = ROOT / "data" / "exp04_val_keys.parquet"

SPLITS = {"0-2->3-4": ([0, 1, 2], [3, 4]), "0-3->4": ([0, 1, 2, 3], [4])}
ALPHAS = [0.0, 0.2, 0.5]
NAME = sys.argv[0]


def header(t: str) -> None:
    print(f"\n{'=' * 92}\n{t}\n{'=' * 92}")


def features_map() -> dict[str, list[str]]:
    base = [c for c in pl.read_parquet(CACHE_TRAIN, n_rows=1).columns
            if c not in ("search_id", "item_id", "day", "target")]
    all_feats = base + NEW_FEATURES + EMB_FEATURES
    return {"v5_121": all_feats, "v5_108": [f for f in all_feats if f not in PRUNE]}


FEATURES = features_map()


def evaluate(frame: pl.DataFrame, scores, val_days) -> dict:
    tmp = frame.with_columns(pl.Series("score", np.asarray(scores, dtype=np.float64)))
    out = {"all": ndcg_at_10(tmp)}
    for d in val_days:
        out[f"day{d}"] = ndcg_at_10(tmp.filter(pl.col("day") == d))
    return out


def train_ranker(split_name: str, name: str, alpha: float, seed: int = SEED,
                 n_estimators: int | None = None, patience: int = 40):
    import lightgbm as lgb

    train_days, val_days = SPLITS[split_name]
    tr = TRAIN.filter(pl.col("day").is_in(train_days))
    va = TRAIN.filter(pl.col("day").is_in(val_days))
    tr_pos, g_tr = positive_grouped(tr)
    va_pos, g_va = positive_grouped(va)
    del tr, va
    y_tr = tr_pos["target"].to_numpy().astype(np.int32)
    y_va = va_pos["target"].to_numpy().astype(np.int32)
    x_tr = to_pandas(tr_pos, FEATURES[name])
    x_va = to_pandas(va_pos, FEATURES[name])
    w = None
    if alpha > 0:
        last = max(train_days)
        w = np.exp(-alpha * (last - tr_pos["day"].to_numpy().astype(np.float64)))

    cfg = CONFIGS[name]
    model = lgb.LGBMRanker(
        objective="rank_xendcg", n_estimators=n_estimators or 1200,
        learning_rate=cfg["lr"], num_leaves=cfg["num_leaves"],
        min_child_samples=cfg["min_child_samples"],
        colsample_bytree=cfg["colsample_bytree"], reg_lambda=cfg["reg_lambda"],
        subsample=0.8, subsample_freq=1, max_bin=127, label_gain=[0, 1, 2, 3],
        lambdarank_truncation_level=cfg["truncation"],
        metric="ndcg", eval_at=[10], n_jobs=-1, random_state=seed, verbose=-1,
    )
    t0 = time.perf_counter()
    callbacks = []
    kw = {}
    if n_estimators is None:
        kw = dict(eval_set=[(x_va, y_va)], eval_group=[g_va])
        callbacks = [lgb.early_stopping(patience, first_metric_only=True, verbose=False)]
    model.fit(x_tr, y_tr, group=g_tr, sample_weight=w,
              categorical_feature=["category_code"], callbacks=callbacks, **kw)
    best = int(model.best_iteration_ or (n_estimators or 1200))
    scores = model.predict(x_va)
    ev = evaluate(va_pos, scores, val_days)
    return ev, best, time.perf_counter() - t0, va_pos, scores


def exp_recency() -> None:
    global TRAIN
    TRAIN = pl.read_parquet(V5_TRAIN)
    header(f"RECENCY: alpha in {ALPHAS}; сплиты {list(SPLITS)}")
    for split_name in SPLITS:
        print(f"\n--- сплит {split_name} ---")
        print(f"  {'features':<8} {'alpha':>6} {'all':>9} {'d3':>9} {'d4':>9} "
              f"{'best':>5} {'sec':>5}")
        base = {}
        for name in ("v5_121", "v5_108"):
            for alpha in ALPHAS:
                ev, best, secs, _, _ = train_ranker(split_name, name, alpha)
                if alpha == 0.0:
                    base[name] = ev
                delta = ev["all"] - base[name]["all"]
                print(f"  {name:<8} {alpha:>6.2f} {ev['all']:>9.6f} "
                      f"{ev.get('day3', float('nan')):>9.6f} {ev.get('day4', float('nan')):>9.6f} "
                      f"{best:>5} {secs:>5.0f}  Δ={delta:+.6f}")


def exp_contact() -> None:
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    header("CONTACT: модель на target==3, z-бленд с основным ранкером (0-2 -> 3-4)")
    keys = pl.read_parquet(VAL_KEYS)
    df = pl.read_parquet(V5_TRAIN)
    tr = df.filter(pl.col("day") <= 2)
    tr_pos, _ = positive_grouped(tr)
    va_pos, _ = positive_grouped(df.filter(pl.col("day") >= 3))
    del df
    keys_va = va_pos.select("search_id", "item_id", "day", "target")
    if not keys_va.equals(keys):
        raise RuntimeError("val-фрейм не совпал с кэшем скоров exp04")
    base = (0.5 * np.load(SCORES_DIR / "lgbm_rank_v5_121.npy")
            + 0.5 * np.load(SCORES_DIR / "lgbm_rank_v5_108.npy"))
    base_z = zscore_within(va_pos, base)
    yv = (va_pos["target"].to_numpy() == 3).astype(np.int8)
    print(f"контактов: train 0-2 {int((tr_pos['target'] == 3).sum()):,} из {tr_pos.height:,}; "
          f"val 3-4 {int(yv.sum()):,} из {va_pos.height:,}")

    for name in ("v5_121", "v5_108"):
        xv = to_pandas(va_pos, FEATURES[name])
        print(f"\n--- {name} ---")
        for label, frame in (("pos-only", tr_pos), ("all-rows", tr.sort("search_id"))):
            xt = to_pandas(frame, FEATURES[name])
            yt = (frame["target"].to_numpy() == 3).astype(np.int8)
            clf = lgb.LGBMClassifier(
                n_estimators=300, learning_rate=0.03, num_leaves=15,
                min_child_samples=200, colsample_bytree=0.7, reg_lambda=5.0,
                subsample=0.8, subsample_freq=1, max_bin=127, n_jobs=-1,
                random_state=SEED, verbose=-1, is_unbalance=False,
            )
            t0 = time.perf_counter()
            clf.fit(xt, yt, categorical_feature=["category_code"])
            p = clf.predict_proba(xv)[:, 1]
            auc = roc_auc_score(yv, p)
            print(f"  {label:<9} AUC(contact)={auc:.4f} ({time.perf_counter() - t0:.0f}s)")
            pz = zscore_within(va_pos, p)
            for w in (0.05, 0.1, 0.2, 0.3):
                s = (1 - w) * base_z + w * pz
                ev = evaluate(va_pos, s, [3, 4])
                print(f"    w={w:.2f}: all={ev['all']:.6f} d3={ev['day3']:.6f} "
                      f"d4={ev['day4']:.6f}")
            del xt


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("exp", choices=["recency", "contact"])
    args = p.parse_args()
    if args.exp == "recency":
        exp_recency()
    else:
        exp_contact()
