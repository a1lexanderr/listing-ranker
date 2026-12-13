"""Воспроизведение финального решения от сырых CSV до submission-top10.txt.

Финальная модель (лучший LB 0.30080692, CV 0.301740):
    LGBMRanker(rank_xendcg), 5 сидов x {v5_121, v5_108}, фиксированное число
    деревьев, z-score внутри search_id, затем 50/50 по двум наборам фич.

Стадии:
    data      train.csv.gz / test.csv.gz -> data/*.parquet (и лёгкий EDA)
    features  exp01 (49 фич + TF-IDF) -> exp02 (v2) -> exp02d (v5, эмбеддинги)
    train     обучение на днях 0-4 и запись submission.csv
    pack      упаковка submission.csv -> submission-top10.txt
    all       всё последовательно (тяжело: TF-IDF, эмбеддинги и 10 моделей LGBM)

Примеры:
    uv run python src/reproduce_final.py --stage data
    uv run python src/reproduce_final.py --stage features
    uv run python src/reproduce_final.py --stage train
    uv run python src/reproduce_final.py --stage pack
    uv run python src/reproduce_final.py --stage all

Промежуточные кэши складываются в data/ (в git не коммитится). Стадию features
можно пропустить, если кэш уже собран. CV финальной модели на сплите
0-2 -> 3-4 воспроизводит src/exp03b_seed_blend.py.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent
SUB = ROOT / "submission.csv"
PACKED = ROOT / "submission-top10.txt"
N_SEEDS = 5


def header(title: str) -> None:
    print(f"\n{'=' * 88}\n{title}\n{'=' * 88}")


def run_step(title: str, script: Path, *args: str) -> None:
    """Запустить стадию отдельным процессом (чистая память, flat-импорты src)."""
    header(title)
    t0 = time.perf_counter()
    cmd = [sys.executable, str(script), *args]
    print("$ " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(f"{script.name}: код {result.returncode}")
    print(f"готово за {time.perf_counter() - t0:.0f} c")


def stage_data() -> None:
    # eda.py: конвертация CSV->parquet, компактные сводки и графики в plots/
    run_step("1/4. ДАННЫЕ: CSV -> PARQUET", SRC / "eda.py")


def stage_features() -> None:
    # exp01: скалярные + TF-IDF фичи (кэш exp01_*_v1.parquet)
    run_step("2/4a. ФИЧИ exp01: 49 фич + TF-IDF",
             SRC / "exp01_features_lgbm.py", "--rebuild", "--features-only")
    # exp02: BM25 / IDF-coverage / relative / cross (кэш exp02_*_v2.parquet)
    run_step("2/4b. ФИЧИ exp02: текстовые v2",
             SRC / "exp02_text_features.py", "--rebuild", "--no-eval")
    # exp02d: эмбеддинги model2vec + relative (кэш exp02_*_v5.parquet)
    run_step("2/4c. ФИЧИ exp02d: эмбеддинги -> v5",
             SRC / "exp02d_embeddings.py", "--no-eval")


def train_final() -> None:
    """Обучить финальный LGBM на днях 0-4 и записать submission.csv."""
    import lightgbm as lgb
    import numpy as np
    import polars as pl

    from exp02_text_features import (
        CACHE_TRAIN, NEW_FEATURES, positive_grouped, to_pandas,
    )
    from exp02d_embeddings import EMB_FEATURES, V5_TEST, V5_TRAIN
    from exp03_tuning import PRUNE, SEED, zscore_within
    from exp03b_seed_blend import CONFIGS, N_TREES

    header("3/4. ОБУЧЕНИЕ ФИНАЛЬНОЙ МОДЕЛИ НА ДНЯХ 0-4")
    t0 = time.perf_counter()
    train = pl.read_parquet(V5_TRAIN)
    test = pl.read_parquet(V5_TEST)
    print(f"train {train.height:,} строк (дни {train['day'].min()}-{train['day'].max()}); "
          f"test {test.height:,} строк")

    base = [c for c in pl.read_parquet(CACHE_TRAIN, n_rows=1).columns
            if c not in ("search_id", "item_id", "day", "target")]
    all_features = base + NEW_FEATURES + EMB_FEATURES
    feature_sets = {
        "v5_121": all_features,
        "v5_108": [f for f in all_features if f not in PRUNE],
    }

    tr_pos, groups = positive_grouped(train)
    y_tr = tr_pos["target"].to_numpy().astype(np.int32)
    print(f"обучающих строк с действием: {tr_pos.height:,}; выдач: {len(groups):,}")

    z_by_set: dict[str, np.ndarray] = {}
    for name, features in feature_sets.items():
        cfg = CONFIGS[name]
        print(f"\n[{name}] фич={len(features)}, деревьев={N_TREES[name]}, "
              f"сидов={N_SEEDS}")
        x_tr = to_pandas(tr_pos, features)
        x_te = to_pandas(test, features)
        zs = []
        for s in range(N_SEEDS):
            model = lgb.LGBMRanker(
                objective="rank_xendcg", n_estimators=N_TREES[name],
                learning_rate=cfg["lr"], num_leaves=cfg["num_leaves"],
                min_child_samples=cfg["min_child_samples"],
                colsample_bytree=cfg["colsample_bytree"],
                reg_lambda=cfg["reg_lambda"], subsample=0.8, subsample_freq=1,
                max_bin=127, label_gain=[0, 1, 2, 3],
                lambdarank_truncation_level=cfg["truncation"],
                metric="ndcg", eval_at=[10], n_jobs=-1,
                random_state=SEED + s, verbose=-1,
            )
            ts = time.perf_counter()
            model.fit(x_tr, y_tr, group=groups,
                      categorical_feature=["category_code"])
            zs.append(zscore_within(test, model.predict(x_te)))
            print(f"  seed {SEED + s}: {time.perf_counter() - ts:.0f} c")
            del model
        # среднее по сидам -> повторная нормировка внутри search_id
        z_by_set[name] = zscore_within(test, np.mean(zs, axis=0))
        del x_tr, x_te, zs

    # финальный скор: равный бленд двух наборов фич (подобран на CV)
    score = 0.5 * z_by_set["v5_121"] + 0.5 * z_by_set["v5_108"]
    out = test.select("search_id", "item_id").with_columns(
        pl.Series("score", np.asarray(score, dtype=np.float64)))
    if out["score"].is_nan().any() or out["score"].is_null().any():
        raise RuntimeError("NaN в финальном скоре")
    if out.select("search_id", "item_id").is_duplicated().any():
        raise RuntimeError("дубликаты пар search_id,item_id")
    out.write_csv(SUB)
    print(f"\n{SUB.name}: {out.height:,} строк, "
          f"{out.n_unique(subset=['search_id', 'item_id']):,} уникальных пар, "
          f"score [{out['score'].min():.4f}, {out['score'].max():.4f}]")
    print(f"обучение и сабмит: {time.perf_counter() - t0:.0f} c")


def stage_train() -> None:
    train_final()


def stage_pack() -> None:
    PACKED.unlink(missing_ok=True)
    run_step("4/4. УПАКОВКА ДЛЯ STEPIK", ROOT / "pack_submission.py",
             str(SUB), "--candidates", str(ROOT / "test.csv.gz"),
             "--output", str(PACKED))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["data", "features", "train", "pack", "all"],
                        default="all")
    args = parser.parse_args()

    if args.stage in ("data", "all"):
        stage_data()
    if args.stage in ("features", "all"):
        stage_features()
    if args.stage in ("train", "all"):
        stage_train()
    if args.stage in ("pack", "all"):
        stage_pack()


if __name__ == "__main__":
    main()
