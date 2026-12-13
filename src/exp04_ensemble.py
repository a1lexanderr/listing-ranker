"""exp04: ансамбль разных семейств моделей на кэше exp02 v5 (121 / 108 фич).

Семейства:
  lgbm_rank — референс exp03b (rank_xendcg, фикс. деревья, 5 сидов, 50/50);
  lgbm_reg  — LGBMRegressor на target (0/1/3), early stopping по кастомному NDCG@10;
  xgb       — XGBRanker: rank:ndcg (линейный gain, ndcg_exp_gain=False) и rank:pairwise;
  cat       — CatBoostRanker: QuerySoftMax и YetiRank.

Валидация: train 0-2 -> val 3-4. Обучение только на выдачах с max(target) > 0,
данные отсортированы по search_id (группы смежные).

Скоры кэшируются в data/exp04_scores/<tag>.npy (порядок строк = val-фрейм,
ключи проверяются по data/exp04_val_keys.parquet), сводка — data/exp04_results.csv.
Фаза blend работает только по кэшу и не грузит большой parquet.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from metrics import FastNDCGAt10, ndcg_at_10, ndcg_details
from exp02_text_features import CACHE_TRAIN, NEW_FEATURES, positive_grouped, to_pandas
from exp02d_embeddings import EMB_FEATURES, V5_TRAIN
from exp03_tuning import PRUNE, SEED, zscore_within
from exp03b_seed_blend import CONFIGS as LGBM_RANK_CONFIGS, N_TREES, N_SEEDS

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
SCORES_DIR = ROOT / "data" / "exp04_scores"
VAL_KEYS = ROOT / "data" / "exp04_val_keys.parquet"
RESULTS = ROOT / "data" / "exp04_results.csv"

XGB_BASE = dict(
    tree_method="hist", device="cpu", n_jobs=-1, learning_rate=0.03,
    min_child_weight=100, subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0,
    eval_metric="ndcg@10", max_bin=128, n_estimators=2000,
    early_stopping_rounds=50, enable_categorical=True, random_state=SEED, verbosity=0,
)
XGB_VARIANTS = {
    "ndcg_d5": dict(objective="rank:ndcg", ndcg_exp_gain=False, max_depth=5),
    "ndcg_d6": dict(objective="rank:ndcg", ndcg_exp_gain=False, max_depth=6),
    "pair_d5": dict(objective="rank:pairwise", max_depth=5),
}

CAT_BASE = dict(
    iterations=1000, learning_rate=0.05, depth=6, border_count=64, rsm=0.7,
    task_type="CPU", thread_count=-1, eval_metric="NDCG:top=10;type=Base",
    bootstrap_type="Bernoulli", subsample=0.8, one_hot_max_size=64,
    od_type="Iter", od_wait=50, use_best_model=True, random_seed=SEED,
    verbose=False, allow_writing_files=False,
)
CAT_VARIANTS = {
    "qsm": dict(loss_function="QuerySoftMax"),
    "yeti": dict(loss_function="YetiRank"),
    "yeti_ctr": dict(loss_function="YetiRank", one_hot_max_size=2),
    "qsm_ctr": dict(loss_function="QuerySoftMax", one_hot_max_size=2),
}

FAM_PREFIX = {"lgbm_rank": "lgbm_rank_", "lgbm_reg": "lgbm_reg_",
              "xgb": "xgb_", "cat": "cat_"}


def header(title: str) -> None:
    print(f"\n{'=' * 92}\n{title}\n{'=' * 92}")


def features_map() -> dict[str, list[str]]:
    base = [c for c in pl.read_parquet(CACHE_TRAIN, n_rows=1).columns
            if c not in ("search_id", "item_id", "day", "target")]
    all_feats = base + NEW_FEATURES + EMB_FEATURES
    return {"v5_121": all_feats, "v5_108": [f for f in all_feats if f not in PRUNE]}


FEATURES = features_map()


# --------------------------------------------------------------------------- #
# данные / метрика / кэш
# --------------------------------------------------------------------------- #
class Split:
    """train 0-2 / val 3-4, только выдачи с max(target) > 0, сортировка по search_id."""

    def __init__(self, df: pl.DataFrame, name: str):
        self.name = name
        self.feats = FEATURES[name]
        tr = df.filter(pl.col("day") <= 2)
        va = df.filter(pl.col("day") >= 3)
        self.tr, self.g_tr = positive_grouped(tr)
        self.va, self.g_va = positive_grouped(va)
        del tr, va
        self.y_tr = self.tr["target"].to_numpy().astype(np.int32)
        self.y_va = self.va["target"].to_numpy().astype(np.int32)
        self.fast = FastNDCGAt10(self.y_va, self.g_va)
        self._frame: pl.DataFrame | None = None
        assert self.tr.height == int(self.g_tr.sum()) and self.va.height == int(self.g_va.sum())
        assert self.tr["search_id"].is_sorted() and self.va["search_id"].is_sorted()
        print(f"[{name}] фич {len(self.feats)}; train {self.tr.height:,} строк / "
              f"{len(self.g_tr):,} выдач; val {self.va.height:,} строк / {len(self.g_va):,} выдач")

    def frame(self) -> pl.DataFrame:
        if self._frame is None:
            self._frame = self.va.select("search_id", "item_id", "day", "target")
        return self._frame

    def evaluate(self, scores) -> dict:
        return eval_scores(self.frame(), scores)


def _sanitize(pdf):
    for c in pdf.columns:
        if pdf[c].dtype == "float32":
            vals = pdf[c].to_numpy()
            if not np.isfinite(vals).all():
                pdf[c] = np.nan_to_num(vals, nan=np.nan, posinf=np.nan, neginf=np.nan)
    return pdf


def pandas_lgbm(split: Split):
    return to_pandas(split.tr, split.feats), to_pandas(split.va, split.feats)


def pandas_xgb(split: Split):
    def conv(frame):
        pdf = _sanitize(frame.select(split.feats).to_pandas())
        for c in split.feats:
            pdf[c] = pdf[c].astype("float32")
        pdf["category_code"] = pdf["category_code"].astype("int32").astype("category")
        return pdf
    return conv(split.tr), conv(split.va)


def pandas_cat(split: Split):
    def conv(frame):
        pdf = _sanitize(frame.select(split.feats).to_pandas())
        for c in split.feats:
            pdf[c] = pdf[c].astype("float32")
        pdf["category_code"] = pdf["category_code"].astype("int32")
        return pdf
    return conv(split.tr), conv(split.va)


def check_val_keys(va: pl.DataFrame) -> None:
    keys = va.select("search_id", "item_id", "day", "target")
    if VAL_KEYS.exists():
        old = pl.read_parquet(VAL_KEYS)
        if not old.equals(keys):
            raise RuntimeError("порядок val-строк изменился: кэш скоров несопоставим")
    else:
        keys.write_parquet(VAL_KEYS)


def record(tag: str, family: str, features: str, variant: str, ev: dict,
           best_iter: int, secs: float, note: str = "") -> None:
    row = {"tag": tag, "family": family, "features": features, "variant": variant,
           "all": ev["all"], "day3": ev["day3"], "day4": ev["day4"],
           "best_iter": int(best_iter), "secs": round(secs, 1), "note": note}
    rows = pl.read_csv(RESULTS).to_dicts() if RESULTS.exists() else []
    rows = [r for r in rows if r.get("tag") != tag]
    rows.append(row)
    pl.DataFrame(rows).write_csv(RESULTS)
    print(f"  -> {tag}: all={ev['all']:.6f} d3={ev['day3']:.6f} d4={ev['day4']:.6f} "
          f"(best={best_iter}, {secs:.0f}s)")


def save_scores(tag: str, scores) -> None:
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(SCORES_DIR / f"{tag}.npy", np.asarray(scores, dtype=np.float64))


def run_model(tag: str, family: str, split: Split, fn, variant: str = "",
              seeds: int = 1) -> None:
    header(f"{family.upper()} {tag}" + (f" ({seeds} сидов)" if seeds > 1 else ""))
    t0 = time.perf_counter()
    parts, best = [], 0
    for i in range(seeds):
        scores, b = fn(split, SEED + i)
        parts.append(np.asarray(scores, dtype=np.float64))
        best = max(best, b) if i else b
        if seeds > 1:
            ev = split.evaluate(scores)
            print(f"  seed {SEED + i}: all={ev['all']:.6f} d3={ev['day3']:.6f} "
                  f"d4={ev['day4']:.6f} (best={b})")
    scores = np.mean(parts, axis=0)
    secs = time.perf_counter() - t0
    ev = split.evaluate(scores)
    save_scores(tag, scores)
    record(tag, family, split.name, variant, ev, best, secs,
           note=f"{seeds} seed(s)" if seeds > 1 else "")


# --------------------------------------------------------------------------- #
# семейства
# --------------------------------------------------------------------------- #
def train_lgbm_rank(split: Split, seed: int = SEED):
    import lightgbm as lgb

    x_tr, x_va = pandas_lgbm(split)
    cfg = LGBM_RANK_CONFIGS[split.name]
    n_trees = N_TREES[split.name]
    zs = []
    for s in range(N_SEEDS):
        model = lgb.LGBMRanker(
            objective="rank_xendcg", n_estimators=n_trees,
            learning_rate=cfg["lr"], num_leaves=cfg["num_leaves"],
            min_child_samples=cfg["min_child_samples"],
            colsample_bytree=cfg["colsample_bytree"], reg_lambda=cfg["reg_lambda"],
            subsample=0.8, subsample_freq=1, max_bin=127, label_gain=[0, 1, 2, 3],
            lambdarank_truncation_level=cfg["truncation"],
            metric="ndcg", eval_at=[10], n_jobs=-1, random_state=SEED + s, verbose=-1,
        )
        t0 = time.perf_counter()
        model.fit(x_tr, split.y_tr, group=split.g_tr,
                  categorical_feature=["category_code"])
        scores = model.predict(x_va)
        zs.append(zscore_within(split.va, scores))
        ev = split.evaluate(scores)
        print(f"  seed {SEED + s}: all={ev['all']:.6f} d3={ev['day3']:.6f} "
              f"d4={ev['day4']:.6f} ({time.perf_counter() - t0:.0f}s)")
    zavg = np.mean(zs, axis=0)
    ev = split.evaluate(zavg)
    print(f"  Z-AVG {N_SEEDS} сидов: all={ev['all']:.6f} d3={ev['day3']:.6f} "
          f"d4={ev['day4']:.6f}")
    return zavg, n_trees


def train_lgbm_reg(split: Split, seed: int = SEED):
    import lightgbm as lgb

    x_tr, x_va = pandas_lgbm(split)
    cfg = LGBM_RANK_CONFIGS[split.name]
    params = dict(
        objective="regression", metric="None", learning_rate=0.03,
        num_leaves=cfg["num_leaves"], min_child_samples=cfg["min_child_samples"],
        colsample_bytree=cfg["colsample_bytree"], reg_lambda=cfg["reg_lambda"],
        subsample=0.8, subsample_freq=1, max_bin=127,
        num_threads=-1, seed=seed, verbose=-1,
    )
    dtr = lgb.Dataset(x_tr, label=split.y_tr, group=split.g_tr,
                      categorical_feature=["category_code"], free_raw_data=False)
    dva = lgb.Dataset(x_va, label=split.y_va, group=split.g_va,
                      reference=dtr, free_raw_data=False)

    def feval(preds, eval_data):
        return "ndcg@10", split.fast(preds), True

    booster = lgb.train(
        params, dtr, num_boost_round=2000, valid_sets=[dva], feval=feval,
        callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False),
                   lgb.log_evaluation(0)],
    )
    best = int(booster.best_iteration or 2000)
    scores = booster.predict(x_va, num_iteration=best)
    print(f"  best_iter={best}, NDCG@10 на val={split.fast(scores):.6f}")
    return scores, best


def train_xgb(split: Split, variant: str, seed: int = SEED):
    import xgboost as xgb

    x_tr, x_va = pandas_xgb(split)
    params = {**XGB_BASE, **XGB_VARIANTS[variant], "random_state": seed}
    model = xgb.XGBRanker(**params)
    model.fit(x_tr, split.y_tr, group=split.g_tr,
              eval_set=[(x_va, split.y_va)], eval_group=[split.g_va], verbose=False)
    best = int(getattr(model, "best_iteration", 0) or params["n_estimators"]) + 1
    scores = model.predict(x_va)
    hist = model.evals_result().get("validation_0", {})
    if hist:
        k = list(hist)[0]
        print(f"  built-in {k}: best={max(hist[k]):.6f} на итерации "
              f"{int(np.argmax(hist[k])) + 1}")
    return scores, best


def train_cat(split: Split, variant: str, seed: int = SEED):
    from catboost import CatBoostRanker, Pool

    x_tr, x_va = pandas_cat(split)
    gid_tr = split.tr["search_id"].rank("dense").to_numpy().astype(np.int64)
    gid_va = split.va["search_id"].rank("dense").to_numpy().astype(np.int64)
    pool_tr = Pool(x_tr, label=split.y_tr, group_id=gid_tr, cat_features=["category_code"])
    pool_va = Pool(x_va, label=split.y_va, group_id=gid_va, cat_features=["category_code"])
    del x_tr, x_va
    model = CatBoostRanker(**{**CAT_BASE, **CAT_VARIANTS[variant], "random_seed": seed})
    model.fit(pool_tr, eval_set=pool_va)
    scores = model.predict(pool_va)
    best = int(model.get_best_iteration() or CAT_BASE["iterations"])
    hist = model.get_evals_result()["validation"]
    k = list(hist)[0]
    print(f"  built-in {k}: best={max(hist[k]):.6f} на итерации {int(np.argmax(hist[k])) + 1}")
    return scores, best


# --------------------------------------------------------------------------- #
# бленд
# --------------------------------------------------------------------------- #
def norm_rank(va: pl.DataFrame, scores) -> np.ndarray:
    tmp = va.select("search_id").with_columns(
        pl.Series("s", np.asarray(scores, dtype=np.float64)))
    n = pl.col("search_id").count().over("search_id")
    return tmp.with_columns(
        pl.when(n > 1)
        .then((pl.col("s").rank("average").over("search_id") - 1) / (n - 1))
        .otherwise(0.5).alias("r")
    )["r"].to_numpy()


def eval_scores(va: pl.DataFrame, scores) -> dict:
    tmp = va.with_columns(pl.Series("score", np.asarray(scores, dtype=np.float64)))
    return {
        "all": ndcg_at_10(tmp),
        "day3": ndcg_at_10(tmp.filter(pl.col("day") == 3)),
        "day4": ndcg_at_10(tmp.filter(pl.col("day") == 4)),
    }


class SubEval:
    """Быстрый NDCG@10 на всём val и на срезе по дню."""

    def __init__(self, va: pl.DataFrame, mask=None):
        self.mask = mask
        sub = va if mask is None else va.filter(pl.Series(mask))
        groups = (sub.group_by("search_id", maintain_order=True)
                  .agg(pl.len())["len"].to_numpy())
        self.ev = FastNDCGAt10(sub["target"].to_numpy(), groups)

    def __call__(self, scores) -> float:
        return self.ev(scores if self.mask is None else scores[self.mask])


def _simplex(k: int, units: int) -> list[list[int]]:
    out: list[list[int]] = []

    def rec(prefix, left):
        if len(prefix) == k - 1:
            out.append(prefix + [left])
            return
        for v in range(left + 1):
            rec(prefix + [v], left - v)

    rec([], units)
    return out


def _per_query(va: pl.DataFrame, scores) -> pl.DataFrame:
    tmp = va.with_columns(pl.Series("score", np.asarray(scores, dtype=np.float64)))
    return ndcg_details(tmp).sort("search_id")


def paired_bootstrap(va: pl.DataFrame, ref, cand, n_boot: int = 1000,
                     seed: int = 0) -> dict:
    """Средняя ΔNDCG по выдачам и 95% CI парного бутстрапа (по search_id)."""
    a = _per_query(va, ref)
    b = _per_query(va, cand)
    joined = a.join(b, on="search_id", suffix="_c")
    days = va.select("search_id", "day")
    joined = joined.join(days, on="search_id", how="left")
    rng = np.random.default_rng(seed)
    out = {}
    for label, part in [("all", joined), ("day3", joined.filter(pl.col("day") == 3)),
                        ("day4", joined.filter(pl.col("day") == 4))]:
        d = (part["ndcg_c"] - part["ndcg"]).to_numpy()
        means = []
        for _ in range(n_boot // 100):
            idx = rng.integers(0, len(d), size=(100, len(d)))
            means.append(d[idx].mean(axis=1))
        means = np.concatenate(means)
        out[label] = (float(d.mean()), float(np.percentile(means, 2.5)),
                      float(np.percentile(means, 97.5)))
    return out


def bootstrap_table(va: pl.DataFrame, ref_scores, items, title: str) -> None:
    header(title)
    print(f"  {'вариант':<44} {'Δall':>9} {'95% CI all':>21} {'Δd3':>9} {'95% CI d3':>21} "
          f"{'Δd4':>9} {'95% CI d4':>21}")
    for label, s in items:
        bs = paired_bootstrap(va, ref_scores, s)
        cells = []
        for key in ("all", "day3", "day4"):
            m, lo, hi = bs[key]
            cells.append(f"{m:>+9.6f} [{lo:>+8.6f},{hi:>+8.6f}]")
        print(f"  {label:<44} " + " ".join(cells))


def phase_blend(step: float = 0.1, topk: int = 12, only: list[str] | None = None,
                custom: list[dict] | None = None,
                tag_custom: list[dict] | None = None) -> None:
    header("БЛЕНД: solo-модели (z-score и ранги внутри search_id)")
    va = pl.read_parquet(VAL_KEYS)
    tags = sorted(p.stem for p in SCORES_DIR.glob("*.npy"))
    if only:
        missing = [t for t in only if t not in tags]
        if missing:
            raise SystemExit(f"нет кэша для {missing}")
        tags = [t for t in tags if t in only]
    if not tags:
        print("нет кэша скоров — сначала запусти фазы моделей")
        return
    raw = {t: np.load(SCORES_DIR / f"{t}.npy") for t in tags}
    for t, s in raw.items():
        if len(s) != va.height:
            raise RuntimeError(f"{t}: {len(s)} скоров != {va.height} val-строк")
    z = {t: zscore_within(va, s) for t, s in raw.items()}
    r = {t: norm_rank(va, s) for t, s in raw.items()}

    print(f"\n{'tag':<22} {'z: all':>9} {'d3':>9} {'d4':>9}   {'r: all':>9} {'d3':>9} {'d4':>9}")
    solo = {}
    for t in tags:
        ez, er = eval_scores(va, z[t]), eval_scores(va, r[t])
        solo[t] = ez["all"]
        print(f"{t:<22} {ez['all']:>9.6f} {ez['day3']:>9.6f} {ez['day4']:>9.6f}   "
              f"{er['all']:>9.6f} {er['day3']:>9.6f} {er['day4']:>9.6f}")

    # --- агрегаты по семействам ---
    header("АГРЕГАТЫ СЕМЕЙСТВ (среднее по вариантам/наборам фич)")
    fam_z, fam_r, fam_tags = {}, {}, {}
    for fam, pref in FAM_PREFIX.items():
        cand = [t for t in tags if t.startswith(pref)]
        if not cand:
            continue
        fam_tags[fam] = cand
        fam_z[fam] = np.mean([z[t] for t in cand], axis=0)
        fam_r[fam] = np.mean([r[t] for t in cand], axis=0)
        best = max(cand, key=lambda t: solo[t])
        ez, er = eval_scores(va, fam_z[fam]), eval_scores(va, fam_r[fam])
        print(f"  {fam:<10} ({len(cand)} моделей; лучшая {best}): "
              f"z all={ez['all']:.6f} d3={ez['day3']:.6f} d4={ez['day4']:.6f} | "
              f"r all={er['all']:.6f} d3={er['day3']:.6f} d4={er['day4']:.6f}")

    fams = list(fam_z)
    ref_z = 0.5 * z["lgbm_rank_v5_121"] + 0.5 * z["lgbm_rank_v5_108"]
    ref_r = 0.5 * r["lgbm_rank_v5_121"] + 0.5 * r["lgbm_rank_v5_108"]
    ref = eval_scores(va, ref_z)

    bootstrap_table(va, ref_z, [(f"{f} (z)", fam_z[f]) for f in fams],
                    "ПАРНЫЙ БУТСТРАП семейств vs ref z (ΔNDCG по выдачам)")
    bootstrap_table(va, ref_r, [(f"{f} (r)", fam_r[f]) for f in fams],
                    "ПАРНЫЙ БУТСТРАП семейств vs ref ранги (ΔNDCG по выдачам)")

    header("РАВНЫЙ БЛЕНД семейств")
    eq_z = np.mean([fam_z[f] for f in fams], axis=0)
    eq_r = np.mean([fam_r[f] for f in fams], axis=0)
    for name, s in (("equal z-score", eq_z), ("equal ранги", eq_r),
                    ("ref LGBM 50/50 (z)", ref_z), ("ref LGBM 50/50 (ранги)", ref_r)):
        e = eval_scores(va, s)
        print(f"  {name:<28} all={e['all']:.6f} d3={e['day3']:.6f} d4={e['day4']:.6f}"
              f"  (Δall={e['all'] - ref['all']:+.6f})")

    # --- принципиальные фиксированные веса семейств ---
    if custom:
        header("ФИКСИРОВАННЫЕ ВЕСА СЕМЕЙСТВ")
        cands: list[tuple[str, np.ndarray, np.ndarray]] = []
        print(f"  {'веса':<46} {'z: all':>9} {'d3':>9} {'d4':>9} {'Δd3':>9} {'Δd4':>9}   "
              f"{'r: all':>9} {'Δd3':>9} {'Δd4':>9}")
        for spec in custom:
            tot = sum(spec.values())
            if abs(tot - 1.0) > 1e-6:
                raise SystemExit(f"веса {spec} не суммируются в 1")
            sz = sum(w * fam_z[f] for f, w in spec.items())
            sr = sum(w * fam_r[f] for f, w in spec.items())
            ez, er = eval_scores(va, sz), eval_scores(va, sr)
            txt = ", ".join(f"{f}={w:.2f}" for f, w in spec.items())
            print(f"  {txt:<46} {ez['all']:>9.6f} {ez['day3']:>9.6f} {ez['day4']:>9.6f} "
                  f"{ez['day3'] - ref['day3']:>+9.6f} {ez['day4'] - ref['day4']:>+9.6f}   "
                  f"{er['all']:>9.6f} {er['day3'] - ref['day3']:>+9.6f} "
                  f"{er['day4'] - ref['day4']:>+9.6f}")
            cands.append((txt, sz, sr))

        bootstrap_table(
            va, ref_z,
            [(f"{txt} [{lab}]", s) for txt, sz, sr in cands
             for lab, s in (("z", sz), ("r", sr))],
            "ПАРНЫЙ БУТСТРАП ΔNDCG по выдачам (vs ref LGBM 50/50 z-score)")

    # --- фиксированные веса по конкретным моделям (tag-level) ---
    if tag_custom:
        header("ФИКСИРОВАННЫЕ ВЕСА ПО МОДЕЛЯМ (tag-level)")
        tcands = []
        print(f"  {'веса':<62} {'z: all':>9} {'d3':>9} {'d4':>9}   {'r: all':>9} {'d3':>9} {'d4':>9}")
        for spec in tag_custom:
            tot = sum(spec.values())
            if abs(tot - 1.0) > 1e-6:
                raise SystemExit(f"веса {spec} не суммируются в 1")
            missing = [t for t in spec if t not in z]
            if missing:
                raise SystemExit(f"нет кэша для {missing}")
            sz = sum(w * z[t] for t, w in spec.items())
            sr = sum(w * r[t] for t, w in spec.items())
            ez, er = eval_scores(va, sz), eval_scores(va, sr)
            txt = ", ".join(f"{t}={w:.2f}" for t, w in spec.items())
            print(f"  {txt:<62} {ez['all']:>9.6f} {ez['day3']:>9.6f} {ez['day4']:>9.6f}   "
                  f"{er['all']:>9.6f} {er['day3']:>9.6f} {er['day4']:>9.6f}")
            tcands.append((txt, sz, sr))
        bootstrap_table(
            va, ref_z,
            [(f"{txt[:58]} [{lab}]", s) for txt, sz, sr in tcands
             for lab, s in (("z", sz), ("r", sr))],
            "ПАРНЫЙ БУТСТРАП ΔNDCG (vs ref LGBM 50/50 z-score)")

    # --- сетка по симплексу весов семейств ---

    # --- сетка по симплексу весов семейств ---
    units = int(round(1 / step))
    combos = _simplex(len(fams), units)
    header(f"СЕТКА ВЕСОВ СЕМЕЙСТВ (шаг {step}, {len(combos)} комбинаций, {len(fams)} семейств: "
           f"{', '.join(fams)})")
    ev_all = SubEval(va)
    ev_d3 = SubEval(va, (va["day"] == 3).to_numpy())
    ev_d4 = SubEval(va, (va["day"] == 4).to_numpy())

    def search(norm: dict, label: str) -> list[tuple]:
        rows = []
        for combo in combos:
            w = np.array(combo, dtype=np.float64) / units
            s = np.zeros(va.height)
            for wi, f in zip(w, fams):
                if wi:
                    s += wi * norm[f]
            rows.append((w, ev_all(s), ev_d3(s), ev_d4(s)))
        rows.sort(key=lambda x: -x[1])
        print(f"\n  топ-{topk} ({label}), точная метрика polars:")
        print(f"    {'weights':<38} {'all':>9} {'d3':>9} {'d4':>9} "
              f"{'Δall':>9} {'Δd3':>9} {'Δd4':>9}")
        for w, a, d3, d4 in rows[:topk]:
            e = eval_scores(va, sum(wi * norm[f] for wi, f in zip(w, fams) if wi))
            wtxt = ", ".join(f"{f}={wi:.1f}" for wi, f in zip(w, fams) if wi)
            print(f"    {wtxt:<38} {e['all']:>9.6f} {e['day3']:>9.6f} {e['day4']:>9.6f} "
                  f"{e['all'] - ref['all']:>+9.6f} {e['day3'] - ref['day3']:>+9.6f} "
                  f"{e['day4'] - ref['day4']:>+9.6f}")
        return rows

    rows_z = search(fam_z, "z-score")
    rows_r = search(fam_r, "ранги")

    # --- кросс-дневная устойчивость выбора весов ---
    header("УСТОЙЧИВОСТЬ ВЫБОРА ВЕСОВ (подбор на одном дне -> проверка на другом)")
    for label, rows in (("z", rows_z), ("r", rows_r)):
        by3 = max(rows, key=lambda x: x[2])
        by4 = max(rows, key=lambda x: x[3])
        ball = max(rows, key=lambda x: x[1])
        for name, pick in (("best d3", by3), ("best d4", by4), ("best all", ball)):
            w, a, d3, d4 = pick
            wtxt = ", ".join(f"{f}={wi:.1f}" for wi, f in zip(w, fams) if wi)
            print(f"  [{label}] {name:<9} {wtxt:<38} all={a:.6f} d3={d3:.6f} d4={d4:.6f}")


# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["lgbm", "reg", "xgb", "cat", "blend", "all"],
                   default="all")
    p.add_argument("--features", choices=["v5_121", "v5_108", "both"], default="both")
    p.add_argument("--xgb-variants", default="ndcg_d5,ndcg_d6,pair_d5")
    p.add_argument("--cat-variants", default="qsm,yeti")
    p.add_argument("--seeds", type=int, default=1,
                   help="сидов на модель (усредняются сырые скоры); lgbm_rank всегда 5")
    p.add_argument("--suffix", default="", help="суффикс к tag при мультисидовом прогоне")
    p.add_argument("--only", default="", help="blend: список tag через запятую")
    p.add_argument("--weights", default="",
                   help="blend: 'cat=0.5,lgbm_rank=0.5;...' (бленды через ;)")
    p.add_argument("--tag-weights", default="",
                   help="blend: 'tag=0.4,tag=0.6;...' веса по конкретным моделям")
    args = p.parse_args()

    names = ["v5_121", "v5_108"] if args.features == "both" else [args.features]

    if args.phase == "blend":
        def parse(spec: str) -> list[dict]:
            out = []
            for part in filter(None, (x.strip() for x in spec.split(";"))):
                out.append({k: float(v) for k, v in
                            (kv.split("=") for kv in part.split(","))})
            return out

        phase_blend(only=[t for t in args.only.split(",") if t] or None,
                    custom=parse(args.weights) or None,
                    tag_custom=parse(args.tag_weights) or None)
        return

    header("0. ДАННЫЕ")
    t0 = time.perf_counter()
    df = pl.read_parquet(V5_TRAIN)
    print(f"v5 train: {df.height:,} строк, {len(df.columns)} колонок, "
          f"{time.perf_counter() - t0:.0f}s")
    splits = {n: Split(df, n) for n in names}
    check_val_keys(splits[names[0]].va)
    del df

    sfx = args.suffix
    for name in names:
        split = splits[name]
        if args.phase in ("lgbm", "all"):
            run_model(f"lgbm_rank_{name}", "lgbm_rank", split,
                      lambda sd, s: train_lgbm_rank(sd), "rank_xendcg_5seeds")
        if args.phase in ("reg", "all"):
            run_model(f"lgbm_reg_{name}{sfx}", "lgbm_reg", split,
                      lambda sd, s: train_lgbm_reg(sd, s), "regression",
                      seeds=args.seeds)
        if args.phase in ("xgb", "all"):
            for v in args.xgb_variants.split(","):
                if v:
                    run_model(f"xgb_{v}_{name}{sfx}", "xgb", split,
                              lambda sd, s, v=v: train_xgb(sd, v, s), v,
                              seeds=args.seeds)
        if args.phase in ("cat", "all"):
            for v in args.cat_variants.split(","):
                if v:
                    run_model(f"cat_{v}_{name}{sfx}", "cat", split,
                              lambda sd, s, v=v: train_cat(sd, v, s), v,
                              seeds=args.seeds)
        del splits[name]

    if args.phase == "all":
        phase_blend()


if __name__ == "__main__":
    main()
