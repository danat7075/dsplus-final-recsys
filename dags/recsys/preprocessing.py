"""Spark-предобработка событий и формирование временного сплита train/test"""

from __future__ import annotations

import logging
from typing import Any, Final

import pandas as pd

SECONDS_IN_DAY: Final[int] = 24 * 60 * 60

logger = logging.getLogger(__name__)


def has_pyspark() -> bool:
    """Проверяет, доступен ли pyspark в текущем окружении Airflow."""
    try:
        import pyspark  # noqa: F401
        return True
    except ImportError:
        return False


def create_spark_session(
    app_name: str = "recsys-preprocessing",
    master: str = "local[2]",
    s3_endpoint: str | None = None,
    s3_access_key: str | None = None,
    s3_secret_key: str | None = None,
    s3_path_style_access: bool = True,
) -> Any:
    """Создаёт SparkSession для локального запуска и работы с S3/MinIO."""
    from pyspark.sql import SparkSession

    builder = (
        SparkSession.builder
        .appName(app_name)
        .master(master)
        .config("spark.hadoop.fs.s3a.committer.name", "file")
        .config("spark.hadoop.fs.s3a.bucket.all.committer.magic.enabled", "false")
    )


    if s3_endpoint:
        ssl_enabled = "true" if s3_endpoint.startswith("https://") else "false"
        builder = (
            builder
            .config("spark.hadoop.fs.s3a.endpoint", s3_endpoint)
            .config(
                "spark.hadoop.fs.s3a.path.style.access",
                str(s3_path_style_access).lower(),
            )
            .config("spark.hadoop.fs.s3a.connection.ssl.enabled", ssl_enabled)
            .config(
                "spark.hadoop.fs.s3a.impl",
                "org.apache.hadoop.fs.s3a.S3AFileSystem",
            )
            .config(
                "spark.hadoop.fs.s3a.s3.client.factory.impl",
                "org.apache.hadoop.fs.s3a.DefaultS3ClientFactory",
            )
        )

    if s3_access_key and s3_secret_key:
        builder = (
            builder
            .config("spark.hadoop.fs.s3a.access.key", s3_access_key)
            .config("spark.hadoop.fs.s3a.secret.key", s3_secret_key)
            .config(
                "spark.hadoop.fs.s3a.aws.credentials.provider",
                "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
            )
        )

    spark = builder.getOrCreate()

    hadoop_version = (
        spark.sparkContext
        ._jvm.org.apache.hadoop.util.VersionInfo.getVersion()
    )
    logger.info("Hadoop version: %s", hadoop_version)
    return spark


def prepare_interactions(
    listens: Any,
    item_features: Any,
    history_start_days_ago: int,
    history_end_days_ago: int,
    min_item_interactions: int = 5,
) -> Any:
    """Готовит train, сохраняя логику pandas-реализации."""
    from pyspark.sql import functions as F

    required_listens = {"uid", "item_id", "timestamp", "played_ratio_pct"}
    missing = required_listens - set(listens.columns)
    if missing:
        raise ValueError(
            f"В listens отсутствуют колонки: {sorted(missing)}"
        )

    item_columns = [
        column
        for column in ("item_id", "album_id", "artist_id", "track_length_seconds")
        if column in item_features.columns
    ]
    if "item_id" not in item_columns:
        raise ValueError("В item_features отсутствует колонка item_id")

    # Удалим пропуски и дубликаты, создадим столбцы target и day
    listens = (
        listens
        .dropna(subset=["uid", "item_id", "timestamp", "played_ratio_pct"])
        .dropDuplicates()
        .withColumn("target", F.when(F.col("played_ratio_pct") >= 50, F.lit(1)).otherwise(F.lit(0)))
        .withColumn("day", F.floor(F.col("timestamp") / SECONDS_IN_DAY).cast("int"))
    )

    max_day = listens.agg(F.max("day").alias("max_day")).first()["max_day"]
    if max_day is None:
        raise ValueError("После фильтрации таблица взаимодействий пуста")

    window_start_day = (
        int(max_day) - history_start_days_ago
    )
    window_end_day = (
        int(max_day) - history_end_days_ago
    )

    
    items = item_features.select(*item_columns)
    for column in ("album_id", "artist_id"):
        if column in items.columns:
            items = items.withColumn(
                column,
                F.coalesce(F.col(column), F.lit(-1)),
            )

    duplicate_item = (
        items
        .groupBy("item_id")
        .count()
        .filter(F.col("count") > 1)
        .limit(1)
        .count()
    )
    if duplicate_item:
        raise ValueError(
            "В item_features есть повторяющиеся item_id; "
            "join может размножить строки"
        )

    # Оставим данные за окно [window_start_day; window_end_day] и присоединим признаки айтемов
    train = (
        listens
        .filter((F.col("day") >= window_start_day) & (F.col("day") <= window_end_day))
        .join(items, on="item_id", how="left")
    )

    # Оставим только айтемы с min_item_interactions+ взаимодействиями в train
    valid_items = (
        train
        .groupBy("item_id")
        .count()
        .filter(F.col("count") >= min_item_interactions)
        .select("item_id")
    )

    # Оставим только валидные айтемы и удалим возможные пропуски
    train = train.join(valid_items, on="item_id", how="inner").dropna()
    
    return train


def run_preprocessing(
    spark: Any,
    listens_uri: str,
    item_features_uri: str,
    train_uri: str,
    history_start_days_ago: int,
    history_end_days_ago: int,
    min_item_interactions: int = 5,
) -> dict[str, str]:
    """Читает исходники из S3, выполняет preprocessing и пишет результат в S3"""
    logger.info("Reading listens from %s", listens_uri)

    # Прочтём данные из S3
    listens = spark.read.parquet(listens_uri)

    logger.info("Reading item features from %s", item_features_uri)
    # Прочтём данные из S3
    item_features = spark.read.parquet(item_features_uri)

    train = prepare_interactions(
        listens=listens,
        item_features=item_features,
        history_start_days_ago=history_start_days_ago,
        history_end_days_ago=history_end_days_ago,
        min_item_interactions=min_item_interactions,
    )

    # Сохраним результат в S3
    logger.info("Writing train to %s", train_uri)
    train.write.mode("overwrite").parquet(train_uri)

    return {
        "train": train_uri
    }


def prepare_interactions_from_file(
    listens_path: str,
    item_features: pd.DataFrame,
    history_start_days_ago: int,
    history_end_days_ago: int,
    min_item_interactions: int = 100,
) -> pd.DataFrame:
    """Экономная по памяти обработка listens с диска по row-group'ам (без загрузки 46 млн строк в RAM)."""
    import gc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(listens_path)

    # Находим максимальный день по колонке timestamp (батчами по 250 тыс. строк)
    max_ts = 0
    for batch in pf.iter_batches(batch_size=250_000, columns=["timestamp"]):
        b_max = int(batch.column(0).to_pandas().max())
        if b_max > max_ts:
            max_ts = b_max
    max_day = max_ts // SECONDS_IN_DAY
    window_start_day = max_day - history_start_days_ago
    window_end_day = max_day - history_end_days_ago
    logger.info("Filtering listens days [%d, %d] (max_day=%d, row_groups=%d)", window_start_day, window_end_day, max_day, pf.num_row_groups)

    parts = []
    # Читаем все исходные колонки, чтобы drop_duplicates совпадал со Spark-веткой
    cols = ["uid", "item_id", "timestamp", "played_ratio_pct", "is_organic"]
    for batch in pf.iter_batches(batch_size=250_000, columns=cols):
        chunk = batch.to_pandas().dropna()
        days = chunk["timestamp"] // SECONDS_IN_DAY
        mask = (days >= window_start_day) & (days <= window_end_day)
        if mask.any():
            sub = chunk.loc[mask].copy()
            sub["uid"] = sub["uid"].astype("int32")
            sub["item_id"] = sub["item_id"].astype("int32")
            sub["timestamp"] = sub["timestamp"].astype("int32")
            sub["played_ratio_pct"] = sub["played_ratio_pct"].astype("int16")
            sub["is_organic"] = sub["is_organic"].astype("int8")
            parts.append(sub)
        del chunk, days, mask

    # Удаляем полные дубликаты по исходным полям (включая границы между батчами) ДО расчёта target
    df = pd.concat(parts, ignore_index=True).drop_duplicates()
    del parts
    gc.collect()

    df["target"] = (df["played_ratio_pct"] >= 50).astype("int8")
    df["day"] = (df["timestamp"] // SECONDS_IN_DAY).astype("int16")
    df = df[["uid", "item_id", "timestamp", "target", "day"]]

    # Фильтруем редкие айтемы ДО join с каталогом, чтобы ещё сильнее снизить пик памяти
    item_counts = df["item_id"].value_counts()
    valid_items = item_counts[item_counts >= min_item_interactions].index
    df = df[df["item_id"].isin(valid_items)].copy()
    del item_counts, valid_items
    gc.collect()

    item_cols = [
        c for c in ("item_id", "album_id", "artist_id", "track_length_seconds")
        if c in item_features.columns
    ]
    items = item_features[item_cols].drop_duplicates("item_id").copy()
    items["item_id"] = items["item_id"].astype("int32")
    for col in ("album_id", "artist_id"):
        if col in items.columns:
            items[col] = items[col].fillna(-1).astype("int32")
    if "track_length_seconds" in items.columns:
        items["track_length_seconds"] = items["track_length_seconds"].astype("int32")

    train = df.merge(items, on="item_id", how="left").dropna().reset_index(drop=True)
    logger.info(
        "Prepared train in pandas: rows=%d, users=%d, items=%d",
        len(train),
        train["uid"].nunique(),
        train["item_id"].nunique(),
    )
    return train