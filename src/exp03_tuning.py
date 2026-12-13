"""exp03: компактный тюнинг rank_xendcg + проверка стабильности + сиды.

Фазы:
  coarse  — 3x3x2 (num_leaves, min_child_samples, colsample_bytree) на v5_121/v5_108
  refine  — для топ-конфигов: reg_lambda x truncation_level
  sanity  — топ-конфиги на сплитах 0-1->2 и 0-3->4
  seeds   — лучший стабильный конфиг, 5 сидов, z-score усреднение внутри search_id

Результаты пишутся в data/tuning_results.csv (можно прерывать и продолжать).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from metrics import ndcg_at_10
from exp02_text_features import (
    NEW_FEATURES, CACHE_TRAIN, positive_grouped, to_pandas,
)
from exp02d_embeddings import EMB_FEATURES, V5_TRAIN

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
warnings.filterwarnings("ignore", message=".*eval_at.*")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "tuning_results.csv"
SEED = 42

PRUNE = {
    "title_in_query", "q_nospace_in_title", "first_token_match", "last_token_match",
    "bigram_cov", "bigram_idf_cov", "max_idf_matched_frac", "rare_token_hit",
    "bigram_idf_cov_rank", "bigram_idf_cov_pct_rank", "bigram_idf_cov_z",
    "bigram_idf_cov_minus_mean", "bigram_idf_cov_max_gap",
}

DEFAULT = dict(num_leaves=31, min_child_samples=200, colsample_bytree=0.8,
               reg_lambda=5.0, truncation=10, lr=0.03)


def header(t: str) -> None:
    print(f"\n{'=' * 90}\n{t}\n{'=' * 90}")


def cfg_key(features_name: str, split: str, params: dict) -> str:
    return json.dumps({"f": features_name, "s": split,
                       **{k: params[k] for k in sorted(params)}}, sort_keys=True)


def load_results() -> list[dict]:
    if RESULTS.exists():
        return pl.read_csv(RESULTS).to_dicts()
    return []


def save_results(rows: list[dict]) -> None:
    if rows:
        pl.DataFrame(rows).write_csv(RESULTS)


class SplitData:
    def __init__(self, df: pl.DataFrame, train_days: list[int], val_days: list[int],
                 features: list[str]):
        self.val_days = val_days
        tr = df.filter(pl.col("day").is_in(train_days))
        va = df.filter(pl.col("day").is_in(val_days))
        self.tr_pos, self.g_tr = positive_grouped(tr)
        self.va_metric, self.g_va = positive_grouped(va)
        self.x_tr = to_pandas(self.tr_pos, features)
        self.y_tr = self.tr_pos["target"].to_numpy().astype(np.int32)
        self.x_va = to_pandas(self.va_metric, features)
        self.y_va = self.va_metric["target"].to_numpy().astype(np.int32)

    def evaluate(self, scores: np.ndarray) -> dict:
        tmp = self.va_metric.with_columns(
            pl.Series("score", np.asarray(scores, dtype=np.float64)))
        out = {"all": ndcg_at_10(tmp)}
        for d in self.val_days:
            out[f"day{d}"] = ndcg_at_10(tmp.filter(pl.col("day") == d))
        return out


def train_one(sd: SplitData, params: dict, seed: int = SEED,
              n_estimators: int = 800, patience: int = 40):
    model = lgb.LGBMRanker(
        objective="rank_xendcg", n_estimators=n_estimators,
        learning_rate=params["lr"], num_leaves=params["num_leaves"],
        min_child_samples=params["min_child_samples"],
        colsample_bytree=params["colsample_bytree"],
        reg_lambda=params["reg_lambda"],
        subsample=0.8, subsample_freq=1, max_bin=127,
        label_gain=[0, 1, 2, 3],
        lambdarank_truncation_level=params["truncation"],
        metric="ndcg", eval_at=[10], n_jobs=-1, random_state=seed, verbose=-1,
    )
    t0 = time.perf_counter()
    model.fit(
        sd.x_tr, sd.y_tr, group=sd.g_tr,
        eval_set=[(sd.x_va, sd.y_va)], eval_group=[sd.g_va],
        categorical_feature=["category_code"],
        callbacks=[lgb.early_stopping(patience, first_metric_only=True, verbose=False),
                   lgb.log_evaluation(0)],
    )
    best = int(model.best_iteration_ or n_estimators)
    scores = model.predict(sd.x_va)
    return model, scores, best, time.perf_counter() - t0


def zscore_within(df: pl.DataFrame, scores: np.ndarray) -> np.ndarray:
    tmp = df.select("search_id").with_columns(
        pl.Series("s", np.asarray(scores, dtype=np.float64)))
    return tmp.with_columns(
        ((pl.col("s") - pl.col("s").mean().over("search_id"))
         / (pl.col("s").std().over("search_id").fill_null(0.0) + 1e-9)).alias("z")
    )["z"].to_numpy()


def run_config(df, features, features_name, split_name, train_days, val_days,
               params, n_estimators, patience, existing_keys, rows):
    key = cfg_key(features_name, split_name, params)
    if key in existing_keys:
        return None
    sd = SplitData(df, train_days, val_days, features)
    _, scores, best, secs = train_one(sd, params, n_estimators=n_estimators, patience=patience)
    ev = sd.evaluate(scores)
    row = {"features": features_name, "split": split_name, "params": json.dumps(params),
           "all": ev["all"], "day3": ev.get("day3"), "day4": ev.get("day4"),
           "best_iter": best, "secs": round(secs, 1)}
    rows.append(row)
    existing_keys.add(key)
    save_results(rows)
    print(f"  {features_name} {split_name} {params} -> all={ev['all']:.6f} "
          f"best={best} ({secs:.0f}s)")
    del sd
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["smoke", "coarse", "refine", "sanity", "seeds", "all"],
                   default="smoke")
    p.add_argument("--features", choices=["v5_121", "v5_108", "both"], default="both")
    p.add_argument("--n-estimators", type=int, default=800)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--seeds", type=int, default=5)
    args = p.parse_args()

    header("0. ДАННЫЕ")
    df = pl.read_parquet(V5_TRAIN)
    base = [c for c in pl.read_parquet(CACHE_TRAIN, n_rows=1).columns
            if c not in ("search_id", "item_id", "day", "target")]
    all_feats = base + NEW_FEATURES + EMB_FEATURES
    FEATS = {
        "v5_121": all_feats,
        "v5_108": [f for f in all_feats if f not in PRUNE],
    }
    names = ["v5_121", "v5_108"] if args.features == "both" else [args.features]
    print(f"v5_121: {len(FEATS['v5_121'])} фич; v5_108: {len(FEATS['v5_108'])} фич")
    print(f"фаза={args.phase}; n_estimators={args.n_estimators}; patience={args.patience}")

    rows = load_results()
    existing = {cfg_key(r["features"], r["split"], json.loads(r["params"])) for r in rows}
    print(f"уже в results: {len(rows)}")

    split_34 = ([0, 1, 2], [3, 4])

    if args.phase == "smoke":
        header("SMOKE")
        run_config(df, FEATS[names[0]], names[0], "3-4", *split_34, DEFAULT,
                   args.n_estimators, args.patience, existing, rows)
        return

    if args.phase in ("coarse", "all"):
        header("1. COARSE: num_leaves x min_child x colsample")
        for name in names:
            for nl, mc, cs in itertools.product([31, 48, 63], [100, 200, 400], [0.6, 0.8]):
                params = {**DEFAULT, "num_leaves": nl, "min_child_samples": mc,
                          "colsample_bytree": cs}
                run_config(df, FEATS[name], name, "3-4", *split_34, params,
                           args.n_estimators, args.patience, existing, rows)

    def top_base_configs(name: str, k: int = 2) -> list[dict]:
        cand = [r for r in rows if r["features"] == name and r["split"] == "3-4"]
        cand.sort(key=lambda r: r["all"], reverse=True)
        out, seen = [], set()
        for r in cand:
            pr = json.loads(r["params"])
            sig = (pr["num_leaves"], pr["min_child_samples"], pr["colsample_bytree"])
            if sig not in seen:
                seen.add(sig)
                out.append(pr)
            if len(out) == k:
                break
        return out

    def top_params(name: str, k: int = 2) -> list[dict]:
        cand = [r for r in rows if r["features"] == name and r["split"] == "3-4"
                and not r.get("note")]
        cand.sort(key=lambda r: r["all"], reverse=True)
        out, seen = [], set()
        for r in cand:
            pr = json.loads(r["params"])
            sig = tuple(sorted(pr.items()))
            if sig not in seen:
                seen.add(sig)
                out.append(pr)
            if len(out) == k:
                break
        return out

    if args.phase in ("refine", "all"):
        header("2. REFINE: reg_lambda x truncation для топ-конфигов")
        for name in names:
            for base_cfg in top_base_configs(name, 2):
                for rl, tr in itertools.product([1.0, 5.0, 10.0], [10, 15]):
                    params = {**base_cfg, "reg_lambda": rl, "truncation": tr}
                    run_config(df, FEATS[name], name, "3-4", *split_34, params,
                               args.n_estimators, args.patience, existing, rows)

    if args.phase in ("sanity", "all"):
        header("3. SANITY: топ-конфиги на 0-1->2 и 0-3->4")
        splits = {"2": ([0, 1], [2]), "4": ([0, 1, 2, 3], [4])}
        for name in names:
            # дефолт как референс для дельт
            for sname, (tr_d, va_d) in splits.items():
                run_config(df, FEATS[name], name, sname, tr_d, va_d, DEFAULT,
                           args.n_estimators, args.patience, existing, rows)
            for params in top_params(name, 3):
                for sname, (tr_d, va_d) in splits.items():
                    run_config(df, FEATS[name], name, sname, tr_d, va_d, params,
                               args.n_estimators, args.patience, existing, rows)

    if args.phase in ("seeds", "all"):
        header("4. SEEDS: z-score усреднение внутри search_id")
        for name in names:
            def get(split, params):
                key = cfg_key(name, split, params)
                for r in rows:
                    if cfg_key(r["features"], r["split"], json.loads(r["params"])) == key:
                        return r["all"]
                return None

            def deltas(params):
                vals = [get(s, params) for s in ("3-4", "2", "4")]
                base = [get(s, DEFAULT) for s in ("3-4", "2", "4")]
                if any(v is None for v in vals) or any(b is None for b in base):
                    return None
                return [v - b for v, b in zip(vals, base)]

            cands = top_params(name, 5)
            best, best_score = None, -1e9
            for params in cands:
                d = deltas(params)
                if d is None:
                    continue
                score = min(d)
                if score > best_score:
                    best, best_score = params, score
            if best is None:
                best = top_params(name, 1)[0]
                print(f"\n{name}: sanity-дельт нет, беру лучший на 3-4 {best}")
            else:
                print(f"\n{name}: лучший стабильный конфиг {best} "
                      f"(min delta={best_score:+.6f}, deltas={deltas(best)})")
            sd = SplitData(df, *split_34, FEATS[name])
            zs = []
            for s in range(args.seeds):
                _, scores, bi, secs = train_one(sd, best, seed=SEED + s,
                                                n_estimators=args.n_estimators,
                                                patience=args.patience)
                zs.append(zscore_within(sd.va_metric, scores))
                print(f"  seed {SEED + s}: best={bi} ({secs:.0f}s)")
            zavg = np.mean(zs, axis=0)
            ev = sd.evaluate(zavg)
            row = {"features": name, "split": "3-4", "params": json.dumps(best),
                   "all": ev["all"], "day3": ev.get("day3"), "day4": ev.get("day4"),
                   "best_iter": -1, "secs": 0.0, "note": f"zavg_{args.seeds}seeds"}
            rows.append(row)
            save_results(rows)
            print(f"  Z-AVG {name}: all={ev['all']:.6f} day3={ev['day3']:.6f} "
                  f"day4={ev['day4']:.6f}")
            del sd


if __name__ == "__main__":
    main()
