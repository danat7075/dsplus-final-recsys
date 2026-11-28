# Финальный проект DS+: Рекомендательная система музыкального стриминга «Муза»

Четыре модели предлагают кандидатов, CatBoost выбирает топ-20 треков. Результаты экспериментов хранятся в MLflow, а Airflow обновляет подборки раз в неделю.

---

## Данные подключения к учебной БД (для проверки)

- **Имя базы данных (`DB_NAME`):** `playground_ds_20260329_c82965ed5e`
- **Пользователь (`user`):** `ds_20260329_c82965ed5e`

---

## Структура репозитория

```text
dsplus-final/
├── ds_plus_final_project.md           # Полный отчёт по этапам 0–6
├── ds_plus_final_EDA.ipynb            # EDA и временное разделение данных на PySpark
├── ds_plus_final_experiments.ipynb    # Обучение генераторов, ранкеров CatBoost и логирование в MLflow
├── models.py                          # Модели генерации кандидатов для экспериментов
├── requirements.txt                   # Зафиксированные версии библиотек (локальное окружение Python 3.11)
├── README.md                          # Инструкция по проекту и артефактам
├── .gitignore                         # Исключение секретов, локальных данных и артефактов
└── dags/
    ├── recsys_batch_inference.py      # Airflow DAG еженедельного пакетного инференса
    └── recsys/
        ├── __init__.py
        ├── config.py                  # Настройки из Airflow Variables
        ├── io_utils.py                # Чтение/запись Parquet, PKL и JSON в S3
        ├── preprocessing.py           # Подготовка окна взаимодействий [T-75; T-30]
        ├── models.py                  # Генераторы кандидатов для DAG
        ├── candidate_generators.py    # Объединение кандидатов без дубликатов
        ├── features.py                # Расчёт исторических признаков ранкера без утечек
        ├── ranking.py                 # Скоринг CatBoost и отбор топ-20 треков
        └── tasks.py                   # Функции 4 задач Airflow (PythonOperator)
```

---

## Расположение артефактов в S3

Бакет проекта: `s3-ds-20260329-c82965ed5e` (исходные таблицы — в корне `s3://s3-ds-source/`).

| Этап | Путь в бакете `s3-ds-20260329-c82965ed5e` | Описание |
|---|---|---|
| Шаг 3 (EDA) | `data/prod/recsys/candgen/train/` | Обучающая выборка (дни `0–250`, `35 383 432` строк) |
| Шаг 3 (EDA) | `data/prod/recsys/candgen/val/` | Валидационная выборка (дни `251–275`, `4 848 177` строк) |
| Шаг 3 (EDA) | `data/prod/recsys/candgen/test/` | Тестовая выборка (дни `276–300`, `5 125 443` строк) |
| Шаг 4 (Модель) | `data/recsys/ranker/catboost_best_model.pkl` | Лучшая модель ранкера (`classifier_default`) |
| Шаг 4 (Модель) | `data/recsys/ranker/ranker_features.json` | Список `23` признаков модели в нужном порядке |
| Шаг 5 (Исходники DAG) | `data/logs/{listens,likes}.parquet`, `data/catalog/item_features.parquet` | Копии исходных таблиц из `s3-ds-source` для чтения Airflow-воркером |
| Шаг 5 (Airflow) | `data/recsys/batch/candgen_train/` | Подготовленное окно `225–270` (`5 507 140` строк) |
| Шаг 5 (Airflow) | `data/recsys/batch/all_candidates.parquet` | Объединённые кандидаты (`2 555 470` пар) |
| Шаг 5 (Airflow) | `data/recsys/batch/ranker_features.parquet` | Таблица признаков ранкера (`2 555 470 × 25`) |
| Шаг 5 (Airflow) | `data/recsys/ranker/recommendations.parquet` | Итоговые топ-20 рекомендаций (`166 480` строк, `8 324` пользователя) |

---

## Основные результаты экспериментов на `test` (`K = 20`)

Оценка и выбор модели выполнены на будущем тестовом периоде (дни `276–300`): `Precision@20`, `Recall@20` и `MAP@20` усреднены по `8 098` пользователям из `val`, у которых есть `target == 1` в `test` (`4 917 344` событий до фильтра по `target`), дизлайкнутые треки исключены; `Coverage@20` посчитан по всей выдаче модели (для ранкера — `8 232` пользователя) ровно по топ-20 от `340 920` треков `train`.

| Модель | Этап | Precision@20 | Recall@20 | MAP@20 | Coverage@20 |
|---|---|---:|---:|---:|---:|
| `popular` (baseline) | Генератор | `0.0332` | `0.0060` | `0.0130` | `0.0007` |
| `als` | Генератор | `0.0513` | `0.0074` | `0.0183` | `0.0287` |
| `interactions_item_knn` | Генератор | `0.0442` | `0.0062` | `0.0155` | `0.0298` |
| `album_artist` | Генератор | `0.0220` | `0.0028` | `0.0084` | `0.1715` |
| **`classifier_default`** (выбрана) | **Ранкер** | **`0.0902`** | **`0.0123`** | **`0.0434`** | **`0.0509`** |

Все 5 экспериментов ранкера залогированы в MLflow (`RecSys_Experiment`).

---

## Настройка окружения

В проекте используются два окружения:
- **Кластер Практикума (шаг 3 — EDA на PySpark):** Python 3.8 + `pyspark==3.3.2` (предустановлены в образе Jupyter/YARN).
- **Локальное окружение экспериментов (шаг 4):** Python 3.11 + зависимости из `requirements.txt`.

1. Установите зависимости для шага 4:
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Создайте локальный файл `.env` (не коммитится в Git) со следующими переменными:
   ```env
   S3_ENDPOINT_URL=https://storage.yandexcloud.net
   S3_BUCKET_NAME=s3-ds-20260329-c82965ed5e
   S3_ACCESS_KEY=<ваш_access_key>
   S3_SECRET_KEY=<ваш_secret_key>
   S3_SOURCE_BUCKET=s3-ds-source
   MLFLOW_TRACKING_URI=<адрес_mlflow_сервера>
   MLFLOW_TRACKING_USERNAME=<логин_mlflow>
   MLFLOW_TRACKING_PASSWORD=<пароль_mlflow>
   ```

---

## Запуск этапов проекта

### 1. EDA и временной сплит (PySpark)
Откройте и выполните все ячейки `ds_plus_final_EDA.ipynb` на кластере Spark (YARN). Ноутбук читает исходные таблицы из `s3://s3-ds-source/`, очищает дубликаты, формирует бинарный таргет (`played_ratio_pct >= 50`), фильтрует редкие треки (`>= 5` взаимодействий) и сохраняет `train`, `val`, `test` в S3.

### 2. Обучение моделей и логирование в MLflow
Откройте и выполните `ds_plus_final_experiments.ipynb`. Ноутбук обучает 4 генератора кандидатов, собирает датасет ранкера с историческими признаками без утечек, обучает 5 вариантов CatBoost на `val`, сравнивает модели на будущем периоде `test` (`target == 1`, `Coverage@20`) и выбирает ранкер по `MAP@20`, логирует запуски в MLflow (`RecSys_Experiment`), а лучшую модель (`catboost_best_model.pkl`) и список признаков (`ranker_features.json`) сохраняет в S3.

### 3. Пакетный инференс в Apache Airflow
1. Убедитесь, что в личном бакете `s3-ds-20260329-c82965ed5e` размещены копии трёх исходных таблиц из `s3-ds-source` (перезаписанные совместимым с pyarrow воркера форматом):
   - `data/logs/listens.parquet`
   - `data/logs/likes.parquet`
   - `data/catalog/item_features.parquet`
2. Задайте в Airflow UI (`Admin → Variables`) следующие 11 переменных:
   - `s3_bucket_name` — `s3-ds-20260329-c82965ed5e`
   - `s3_access_key` — ключ доступа к S3
   - `s3_secret_key` — секретный ключ S3
   - `s3_endpoint_url` — `https://storage.yandexcloud.net`
   - `s3_listens_path` — `data/logs/listens.parquet`
   - `s3_likes_path` — `data/logs/likes.parquet`
   - `s3_item_features_path` — `data/catalog/item_features.parquet`
   - `s3_recsys_work_dir` — `data/recsys/batch`
   - `s3_model_key` — `data/recsys/ranker/catboost_best_model.pkl`
   - `s3_features_path` — `data/recsys/ranker/ranker_features.json`
   - `s3_published_recs_path` — `data/recsys/ranker/recommendations.parquet`
3. Включите и запустите DAG `recsys_batch_inference` (расписание `0 20 * * 0`, воскресенье 20:00 UTC).
4. Порядок выполнения задач: `preprocess_data >> generate_candidates >> build_ranker_features >> rerank_candidates`.
5. Результат появится в `s3://s3-ds-20260329-c82965ed5e/data/recsys/ranker/recommendations.parquet` (колонки `uid`, `item_id`, `rank`, `ranker_score`).
