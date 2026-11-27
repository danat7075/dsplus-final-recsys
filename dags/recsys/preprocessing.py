"""Spark-предобработка событий и формирование временного сплита train/test"""

from __future__ import annotations

import logging
from typing import Final

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

SECONDS_IN_DAY: Final[int] = 24 * 60 * 60

logger = logging.getLogger(__name__)


def create_spark_session(
    app_name: str = "recsys-preprocessing",
    master: str = "local[2]",
    s3_endpoint: str | None = None,
    s3_access_key: str | None = None,
    s3_secret_key: str | None = None,
    s3_path_style_access: bool = True,
) -> SparkSession:
    """Создаёт SparkSession для локального запуска и работы с S3/MinIO."""

    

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
    listens: DataFrame,
    item_features: DataFrame,
    history_start_days_ago: int,
    history_end_days_ago: int,
    min_item_interactions: int = 5,
) -> tuple[DataFrame, DataFrame]:
    """Готовит train, сохраняя логику pandas-реализации."""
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
    spark: SparkSession,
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