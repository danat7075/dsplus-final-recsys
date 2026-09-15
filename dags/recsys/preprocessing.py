"""Spark-предобработка событий и формирование временного train/test split."""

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
        # Создайте Spark-сессию
        # your code is here ╰( ͡° ͜ʖ ͡° )つ▬▬ι═══════  bzzzzzzzzzz
    )


    if s3_endpoint:
        builder = (
            builder
            .config("spark.hadoop.fs.s3a.endpoint", s3_endpoint)
            .config(
                "spark.hadoop.fs.s3a.path.style.access",
                str(s3_path_style_access).lower(),
            )
            .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
            .config(
                "spark.hadoop.fs.s3a.impl",
                "org.apache.hadoop.fs.s3a.S3AFileSystem",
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
    """Готовит train, сохраняя логику Pandas-реализации."""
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

    # Удалите пропуски и дубликаты
    # Создайте столбцы target и day
    listens = # your code is here ╰( ͡° ͜ʖ ͡° )つ▬▬ι═══════  bzzzzzzzzzz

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

    # Оставьте данные только между днями [window_start_day;window_end_day]
    # Присоедините признаки айтемов
    train = # your code is here ╰( ͡° ͜ʖ ͡° )つ▬▬ι═══════  bzzzzzzzzzz

    # Оставьте только те айтемы, которые имеют min_item_interactions+ взаимодействий в обучающей выборке
    valid_items = # your code is here ╰( ͡° ͜ʖ ͡° )つ▬▬ι═══════  bzzzzzzzzzz

    # Оставьте только строки с валидными айтемами
    # Не забудьте удалить пропуски, если они будут
    train = # your code is here ╰( ͡° ͜ʖ ͡° )つ▬▬ι═══════  bzzzzzzzzzz
    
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
    """Читает исходники из S3, выполняет preprocessing и пишет результат в S3."""
    logger.info("Reading listens from %s", listens_uri)

    # Прочтите данные из S3
    listens = # your code is here ╰( ͡° ͜ʖ ͡° )つ▬▬ι═══════  bzzzzzzzzzz

    logger.info("Reading item features from %s", item_features_uri)
    # Прочтите данные из S3
    item_features = # your code is here ╰( ͡° ͜ʖ ͡° )つ▬▬ι═══════  bzzzzzzzzzz

    train = prepare_interactions(
        listens=listens,
        item_features=item_features,
        history_start_days_ago=history_start_days_ago,
        history_end_days_ago=history_end_days_ago,
        min_item_interactions=min_item_interactions,
    )

    # Сохраните данные в S3
    logger.info("Writing train to %s", train_uri)
    train # your code is here ╰( ͡° ͜ʖ ͡° )つ▬▬ι═══════  bzzzzzzzzzz

    return {
        "train": train_uri
    }