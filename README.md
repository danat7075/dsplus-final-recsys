# Финальный проект DS+: Рекомендательная система музыкального стриминга «Муза»

Двухуровневая система рекомендаций треков (генерация кандидатов + ранжирование на CatBoost) с логированием экспериментов в MLflow и автоматическим еженедельным пакетным расчётом рекомендаций в Apache Airflow.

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
├── requirements.txt                   # Зафиксированные версии библиотек
├── README.md                          # Инструкция по проекту и артефактам
├── .gitignore                         # Исключение секретов, локальных данных и артефактов
└── dags/
    ├── recsys_batch_inference.py      # Airflow DAG еженедельного пакетного инференса
    └── recsys/
        ├── __init__.py
        ├── config.py                  # Настройки из Airflow Variables
        ├── io_utils.py                # Чтение/запись Parquet, PKL и JSON в S3
        ├── preprocessing.py           # Подготовка 45-дневного окна взаимодействий
        ├── models.py                  # Генераторы кандидатов для DAG
        ├── candidate_generators.py    # Объединение кандидатов без дубликатов
        ├── features.py                # Расчёт исторических признаков ранкера без утечек
        ├── ranking.py                 # Скоринг CatBoost и отбор топ-20 треков
        └── tasks.py                   # Функции 4 задач Airflow (PythonOperator)
```

---

## Расположение артефактов в S3

Бакет проекта: `s3-ds-20260329-c82965ed5e` (исходные таблицы — `s3://s3-ds-source/`).

| Этап | Путь в бакете `s3-ds-20260329-c82965ed5e` | Описание |
|---|---|---|
| Шаг 3 (EDA) | `data/prod/recsys/candgen/train/` | Обучающая выборка (дни `0–250`, `35 383 432` строк) |
| Шаг 3 (EDA) | `data/prod/recsys/candgen/val/` | Валидационная выборка (дни `251–275`, `4 848 177` строк) |
| Шаг 3 (EDA) | `data/prod/recsys/candgen/test/` | Тестовая выборка (дни `276–300`, `5 125 443` строк) |
| Шаг 4 (Модель) | `data/recsys/ranker/catboost_best_model.pkl` | Лучшая модель ранкера (`classifier_default`) |
| Шаг 4 (Модель) | `data/recsys/ranker/ranker_features.json` | Список `23` признаков модели в нужном порядке |
| Шаг 5 (Airflow) | `data/recsys/batch/candgen_train/` | Подготовленное окно `T-75..T-30` (`5 507 140` строк) |
| Шаг 5 (Airflow) | `data/recsys/batch/all_candidates.parquet` | Объединённые кандидаты (`2 555 470` пар) |
| Шаг 5 (Airflow) | `data/recsys/batch/ranker_features.parquet` | Таблица признаков ранкера (`2 555 470 × 25`) |
| Шаг 5 (Airflow) | `data/recsys/ranker/recommendations.parquet` | Итоговые топ-20 рекомендаций (`166 480` строк, `8 324` пользователя) |

---

## Основные результаты экспериментов (`K = 20`)

| Модель | Этап | Precision@20 | Recall@20 | MAP@20 | Coverage |
|---|---|---:|---:|---:|---:|
| `popular` (baseline) | Генератор | `0.0598` | `0.0085` | `0.0282` | `0.0018` |
| `als` | Генератор | `0.0856` | `0.0092` | `0.0361` | `0.0547` |
| `interactions_item_knn` | Генератор | `0.0732` | `0.0074` | `0.0308` | `0.0984` |
| `album_artist` | Генератор | `0.0353` | `0.0036` | `0.0144` | `0.4074` |
| **`classifier_default`** (выбрана) | **Ранкер** | **`0.1624`** | **`0.0181`** | **`0.1034`** | **`0.0502`** |

Все 5 экспериментов ранкера залогированы в MLflow (`RecSys_Experiment`).

---

## Настройка окружения

1. Установите зависимости:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Создайте локальный файл `.env` (не коммитится в Git) со следующими переменными:
   ```env
   S3_ENDPOINT_URL=https://storage.yandexcloud.net
   S3_BUCKET_NAME=s3-ds-20260329-c82965ed5e
   S3_ACCESS_KEY=<ваш_access_key>
   S3_SECRET_KEY=<ваш_secret_key>
   S3_SOURCE_BUCKET_NAME=s3-ds-source
   MLFLOW_TRACKING_URI=<адрес_mlflow_сервера>
   MLFLOW_TRACKING_USERNAME=<логин_mlflow>
   MLFLOW_TRACKING_PASSWORD=<пароль_mlflow>
   ```

---

## Запуск этапов проекта

### 1. EDA и временной сплит (PySpark)
Откройте и выполните все ячейки `ds_plus_final_EDA.ipynb` на кластере Spark (YARN). Ноутбук очищает сырые таблицы, формирует бинарный таргет (`played_ratio_pct >= 50`), фильтрует редкие треки (`>= 5` взаимодействий) и сохраняет `train`, `val`, `test` в S3.

### 2. Обучение моделей и логирование в MLflow
Откройте и выполните `ds_plus_final_experiments.ipynb`. Ноутбук обучает 4 генератора кандидатов, собирает датасет ранкера с историческими признаками без утечек, обучает и логирует 5 вариантов CatBoost в MLflow (`RecSys_Experiment`), а лучшую модель (`catboost_best_model.pkl`) и список признаков (`ranker_features.json`) сохраняет в S3.

### 3. Пакетный инференс в Apache Airflow
1. Задайте в Airflow UI (`Admin → Variables`) следующие 11 переменных:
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
2. Включите и запустите DAG `recsys_batch_inference`.
3. Порядок выполнения задач: `preprocess_data >> generate_candidates >> build_ranker_features >> rerank_candidates`.
4. Результат появится в `s3://s3-ds-20260329-c82965ed5e/data/recsys/ranker/recommendations.parquet` (колонки `uid`, `item_id`, `rank`, `ranker_score`).
