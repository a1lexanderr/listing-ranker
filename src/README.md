# Карта `src/`

Все модули используют «плоские» импорты (`from metrics import ...`), поэтому
запускать их нужно из корня проекта:

```bash
uv run python src/<script>.py
```

## Финальный воспроизводимый пайплайн

| Файл | Роль |
|---|---|
| `reproduce_final.py` | **Главный вход.** `data -> features -> train -> pack`, финальный LGBM и `submission.csv` / `submission-top10.txt`. |
| `metrics.py` | `ndcg_at_10`, `ndcg_details`, `ndcg_at_10_by`, `FastNDCGAt10` — метрика задачи. |
| `exp01_features_lgbm.py` | Базовый кэш фич: скалярные признаки, within-search относительные, TF-IDF cosine. |
| `exp02_text_features.py` | Текстовые фичи v2: BM25, IDF-coverage, n-граммы, cross-фичи. |
| `exp02d_embeddings.py` | Эмбеддинги `model2vec` + relative/cross, сборка кэша `v5`. |
| `exp03_tuning.py` | Конфиги `rank_xendcg`, `PRUNE`, `SEED`, `zscore_within`, sanity-сплиты. |
| `exp03b_seed_blend.py` | CV финальной схемы: 5 сидов, фиксированные деревья, бленд `v5_121`/`v5_108`. |
| `eda.py`, `eda_extra.py` | Конвертация CSV→parquet, EDA, adversarial validation, графики в `plots/`. |
| `check_hypotheses.py` | Проверки гипотез EDA (константность location/category и т.п.). |
| `eval_pctr_baseline.py` | Абсолютный бейзлайн сортировки по `pctr`. |
| `baseline_lgbm.py` | Первый ML-бейзлайн: classifier vs lambdarank. |

## Исследовательские и отрицательные эксперименты

Эти скрипты не нужны для финального сабмита; они фиксируют историю поиска
и воспроизводят отвергнутые варианты.

| Файл | Что проверяет | Итог |
|---|---|---|
| `exp02b_rank_fusion.py` | rank-fusion кросс-фичи pctr × текст | хуже (0.2976) |
| `exp02c_fuzzy.py` | fuzzy-совпадения `rapidfuzz` | хуже (0.2964) |
| `exp02e_topref.py` | top-reference кросс-фичи | хуже (0.2987) |
| `exp04_ensemble.py` | LGBM / XGB / CatBoost, бленды и бутстрап | CV +0.0006, LB −0.0026 |
| `exp04_final.py` | обучение отвергнутого ансамбля на 0–4 | сабмит бленда |
| `exp05_recency_contact.py` | recency-веса и контакт-модель | оба минус |
| `exp05b_feature_subsets.py` | третье подмножество фич `v5_114` | минус |

Подробные числа — в корневом `README.md` и в шапках самих скриптов.
