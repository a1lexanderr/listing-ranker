"""exp04_final: обучение на днях 0-4 + бленд рангов (исследовательский скрипт).

Канонический финальный пайплайн — ``src/reproduce_final.py`` (чистый LGBM).
Этот скрипт оставлен для воспроизведения отвергнутого ансамбля LGBM/CatBoost/XGB:
на CV он дал +0.0006, но на Stepik — −0.0026, поэтому в финал не пошёл.

Ансамбль (согласован по CV 0-2 -> 3-4, см. README):
    0.40 * LGBM ranker   (5 сидов x {v5_121, v5_108})
  + 0.50 * CatBoost YetiRank (5 сидов x {v5_121, v5_108})
  + 0.10 * XGBRanker     (2 сида x {ndcg_d5, pair_d5} x {v5_121, v5_108})

Внутри семейства скоры всех моделей переводятся в percentile-rank внутри search_id
и усредняются; затем семейства смешиваются с весами выше.

Фазы: lgbm / cat / xgb / blend. Предсказания на test кэшируются в
data/exp04_final/<tag>.npy (порядок = строки exp02_test_v5.parquet).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from exp02_text_features import CACHE_TRAIN, NEW_FEATURES, positive_grouped, to_pandas
from exp02d_embeddings import EMB_FEATURES, V5_TEST, V5_TRAIN
from exp03_tuning import PRUNE, SEED, zscore_within
from exp03b_seed_blend import CONFIGS as LGBM_RANK_CONFIGS, N_TREES

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "exp04_final"
SUB = ROOT / "submission.csv"

# фиксированное число деревьев на 0-4 (~best_iter на val * 1.1)
CAT_ITERS = {"v5_121": 251, "v5_108": 385}
XGB_TREES = {
    ("ndcg_d5", "v5_121"): 243, ("ndcg_d5", "v5_108"): 300,
    ("pair_d5", "v5_121"): 663, ("pair_d5", "v5_108"): 872,
}
N_SEEDS = {"lgbm": 5, "cat": 5, "xgb": 2}

WEIGHTS = {"lgbm_rank": 0.40, "cat": 0.50, "xgb": 0.10}
FAMILY_TAGS = {
    "lgbm_rank": ["lgbm_rank_v5_121", "lgbm_rank_v5_108"],
    "cat": ["cat_yeti_v5_121", "cat_yeti_v5_108"],
    "xgb": ["xgb_ndcg_d5_v5_121", "xgb_ndcg_d5_v5_108",
            "xgb_pair_d5_v5_121", "xgb_pair_d5_v5_108"],
}

XGB_PARAMS = dict(
    tree_method="hist", device="cpu", nthread=-1, eta=0.03,
    min_child_weight=100, subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0,
    max_bin=128,
)
XGB_VARIANTS = {
    "ndcg_d5": dict(objective="rank:ndcg", ndcg_exp_gain=False, max_depth=5),
    "pair_d5": dict(objective="rank:pairwise", max_depth=5),
}
CAT_PARAMS = dict(
    loss_function="YetiRank", learning_rate=0.05, depth=6, border_count=64, rsm=0.7,
    task_type="CPU", thread_count=-1, bootstrap_type="Bernoulli", subsample=0.8,
    one_hot_max_size=64, verbose=False, allow_writing_files=False,
)


def header(t: str) -> None:
    print(f"\n{'=' * 92}\n{t}\n{'=' * 92}")


def features_map() -> dict[str, list[str]]:
    base = [c for c in pl.read_parquet(CACHE_TRAIN, n_rows=1).columns
            if c not in ("search_id", "item_id", "day", "target")]
    all_feats = base + NEW_FEATURES + EMB_FEATURES
    return {"v5_121": all_feats, "v5_108": [f for f in all_feats if f not in PRUNE]}


FEATURES = features_map()


def _sanitize(pdf):
    for c in pdf.columns:
        if pdf[c].dtype == "float32":
            vals = pdf[c].to_numpy()
            if not np.isfinite(vals).all():
                pdf[c] = np.nan_to_num(vals, nan=np.nan, posinf=np.nan, neginf=np.nan)
    return pdf


def to_pandas_xgb(frame, feats):
    pdf = _sanitize(frame.select(feats).to_pandas())
    for c in feats:
        pdf[c] = pdf[c].astype("float32")
    pdf["category_code"] = pdf["category_code"].astype("int32").astype("category")
    return pdf


def to_pandas_cat(frame, feats):
    pdf = _sanitize(frame.select(feats).to_pandas())
    for c in feats:
        pdf[c] = pdf[c].astype("float32")
    pdf["category_code"] = pdf["category_code"].astype("int32")
    return pdf


def rank_within(frame: pl.DataFrame, scores) -> np.ndarray:
    tmp = frame.select("search_id").with_columns(
        pl.Series("s", np.asarray(scores, dtype=np.float64)))
    n = pl.col("search_id").count().over("search_id")
    return tmp.with_columns(
        pl.when(n > 1)
        .then((pl.col("s").rank("average").over("search_id") - 1) / (n - 1))
        .otherwise(0.5).alias("r")
    )["r"].to_numpy()


class FinalData:
    def __init__(self, name: str, train: pl.DataFrame, test: pl.DataFrame):
        self.name = name
        self.feats = FEATURES[name]
        self.tr, self.g_tr = positive_grouped(train)
        self.y_tr = self.tr["target"].to_numpy().astype(np.int32)
        self.te = test
        assert self.tr.height == int(self.g_tr.sum())
        assert self.tr["search_id"].is_sorted()
        print(f"[{name}] фич {len(self.feats)}; train {self.tr.height:,} строк / "
              f"{len(self.g_tr):,} выдач; test {self.te.height:,} строк")


# --------------------------------------------------------------------------- #
def run_lgbm(name: str, data: FinalData) -> None:
    import lightgbm as lgb

    header(f"LGBM RANKER {name}: {N_SEEDS['lgbm']} сидов, {N_TREES[name]} деревьев")
    x_tr = to_pandas(data.tr, data.feats)
    x_te = to_pandas(data.te, data.feats)
    cfg = LGBM_RANK_CONFIGS[name]
    zs = []
    for s in range(N_SEEDS["lgbm"]):
        model = lgb.LGBMRanker(
            objective="rank_xendcg", n_estimators=N_TREES[name],
            learning_rate=cfg["lr"], num_leaves=cfg["num_leaves"],
            min_child_samples=cfg["min_child_samples"],
            colsample_bytree=cfg["colsample_bytree"], reg_lambda=cfg["reg_lambda"],
            subsample=0.8, subsample_freq=1, max_bin=127, label_gain=[0, 1, 2, 3],
            lambdarank_truncation_level=cfg["truncation"],
            metric="ndcg", eval_at=[10], n_jobs=-1, random_state=SEED + s, verbose=-1,
        )
        t0 = time.perf_counter()
        model.fit(x_tr, data.y_tr, group=data.g_tr,
                  categorical_feature=["category_code"])
        zs.append(zscore_within(data.te, model.predict(x_te)))
        print(f"  seed {SEED + s}: {time.perf_counter() - t0:.0f}s")
    scores = np.mean(zs, axis=0)
    np.save(OUT_DIR / f"lgbm_rank_{name}.npy", scores)
    print(f"  сохранено lgbm_rank_{name}.npy ({len(scores):,})")
    del x_tr, x_te


def run_cat(name: str, data: FinalData) -> None:
    from catboost import CatBoostRanker, Pool

    n_iter = CAT_ITERS[name]
    header(f"CATBOOST YETIRANK {name}: {N_SEEDS['cat']} сидов, {n_iter} итераций")
    x_tr = to_pandas_cat(data.tr, data.feats)
    x_te = to_pandas_cat(data.te, data.feats)
    gid = data.tr["search_id"].rank("dense").to_numpy().astype(np.int64)
    pool_tr = Pool(x_tr, label=data.y_tr, group_id=gid, cat_features=["category_code"])
    pool_te = Pool(x_te, cat_features=["category_code"])
    del x_tr, x_te
    parts = []
    for s in range(N_SEEDS["cat"]):
        model = CatBoostRanker(iterations=n_iter, random_seed=SEED + s, **CAT_PARAMS)
        t0 = time.perf_counter()
        model.fit(pool_tr)
        parts.append(np.asarray(model.predict(pool_te), dtype=np.float64))
        print(f"  seed {SEED + s}: {time.perf_counter() - t0:.0f}s")
    scores = np.mean(parts, axis=0)
    np.save(OUT_DIR / f"cat_yeti_{name}.npy", scores)
    print(f"  сохранено cat_yeti_{name}.npy ({len(scores):,})")
    del pool_tr, pool_te, parts


def run_xgb(variant: str, name: str, data: FinalData) -> None:
    import xgboost as xgb

    n_trees = XGB_TREES[(variant, name)]
    header(f"XGB {variant} {name}: {N_SEEDS['xgb']} сида, {n_trees} деревьев")
    x_tr = to_pandas_xgb(data.tr, data.feats)
    x_te = to_pandas_xgb(data.te, data.feats)
    dtr = xgb.DMatrix(x_tr, label=data.y_tr, group=data.g_tr,
                      enable_categorical=True, nthread=-1)
    dte = xgb.DMatrix(x_te, enable_categorical=True, nthread=-1)
    del x_tr, x_te
    parts = []
    for s in range(N_SEEDS["xgb"]):
        params = {**XGB_PARAMS, **XGB_VARIANTS[variant], "seed": SEED + s}
        t0 = time.perf_counter()
        booster = xgb.train(params, dtr, num_boost_round=n_trees)
        parts.append(booster.predict(dte))
        print(f"  seed {SEED + s}: {time.perf_counter() - t0:.0f}s")
    scores = np.mean(parts, axis=0)
    np.save(OUT_DIR / f"xgb_{variant}_{name}.npy", scores)
    print(f"  сохранено xgb_{variant}_{name}.npy ({len(scores):,})")
    del dtr, dte, parts


# --------------------------------------------------------------------------- #
def phase_blend(test: pl.DataFrame, weights: dict | None = None, norm: str = "rank",
                output: Path | None = None, quiet: bool = False) -> None:
    weights = weights or WEIGHTS
    output = output or SUB
    header(f"БЛЕНД [{norm}] " + ", ".join(f"{w:.2f}*{f}" for f, w in weights.items()))
    missing = [t for fam in FAMILY_TAGS.values() for t in fam
               if not (OUT_DIR / f"{t}.npy").exists()]
    if missing:
        raise SystemExit(f"нет предсказаний: {missing}")

    fam_scores = {}
    for fam, tags in FAMILY_TAGS.items():
        if weights.get(fam, 0.0) == 0.0:
            continue
        parts = []
        for t in tags:
            s = np.load(OUT_DIR / f"{t}.npy")
            if len(s) != test.height:
                raise RuntimeError(f"{t}: {len(s)} != {test.height}")
            parts.append(rank_within(test, s) if norm == "rank"
                         else zscore_within(test, s))
        fam_scores[fam] = np.mean(parts, axis=0)
        if not quiet:
            print(f"  семейство {fam}: {len(tags)} моделей")

    score = sum(w * fam_scores[f] for f, w in weights.items() if f in fam_scores)
    out = test.select("search_id", "item_id").with_columns(
        pl.Series("score", np.asarray(score, dtype=np.float64)))
    if out["score"].is_nan().any() or out["score"].is_null().any():
        raise RuntimeError("NaN в финальном скоре")
    out.write_csv(output)
    print(f"{output.name}: {out.height:,} строк, "
          f"{out.n_unique(subset=['search_id', 'item_id']):,} пар, "
          f"score [{out['score'].min():.4f}, {out['score'].max():.4f}]")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["lgbm", "cat", "xgb", "blend", "all"],
                   default="all")
    p.add_argument("--features", choices=["v5_121", "v5_108", "both"], default="both")
    p.add_argument("--xgb-variants", default="ndcg_d5,pair_d5")
    p.add_argument("--weights", default="", help="blend: 'lgbm_rank=0.8,cat=0.2'")
    p.add_argument("--norm", choices=["rank", "z"], default="rank")
    p.add_argument("--output", default="", help="имя csv для blend")
    args = p.parse_args()
    names = ["v5_121", "v5_108"] if args.features == "both" else [args.features]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    header("0. ДАННЫЕ 0-4 + TEST")
    t0 = time.perf_counter()
    train = pl.read_parquet(V5_TRAIN)
    test = pl.read_parquet(V5_TEST)
    print(f"train {train.height:,} строк (дни {train['day'].min()}-{train['day'].max()}); "
          f"test {test.height:,} строк; {time.perf_counter() - t0:.0f}s")

    if args.phase == "blend":
        w = ({k: float(v) for k, v in (kv.split("=") for kv in args.weights.split(","))}
             if args.weights else None)
        phase_blend(test, weights=w, norm=args.norm,
                    output=(ROOT / args.output) if args.output else None)
        return

    for name in names:
        data = FinalData(name, train, test)
        if args.phase in ("lgbm", "all"):
            run_lgbm(name, data)
        if args.phase in ("cat", "all"):
            run_cat(name, data)
        if args.phase in ("xgb", "all"):
            for v in filter(None, args.xgb_variants.split(",")):
                run_xgb(v, name, data)
        del data

    if args.phase == "all":
        phase_blend(test)


if __name__ == "__main__":
    main()
