"""Airflow-callable этапы batch-инференса рекомендательной системы"""

import logging
from .candidate_generators import merge_candidates
from .models import (
    PopularRecommender,
    ALSRecommender,
    AlbumArtistRecommender,
    InteractionItemKNNRecommender
)
from .config import Settings
from .features import (
    attach_ranker_features,
    compute_train_history_stats,
    compute_user_artist_likes,
)
from .io_utils import get_s3_client, read_table, write_table, load_json, load_pickle
from .preprocessing import (
    create_spark_session,
    has_pyspark,
    prepare_interactions_from_file,
    run_preprocessing,
)
from .ranking import rerank

logger = logging.getLogger(__name__)


def preprocess_data(settings: Settings | None = None):
    """Готовит историю взаимодействий для генерации кандидатов"""
    settings = settings or Settings()

    if not has_pyspark():
        import os
        import tempfile

        logger.info("PySpark недоступен в окружении Airflow — выполняем предобработку с диска по row-group'ам")
        s3 = get_s3_client()
        item_features = read_table(
            settings.s3_bucket,
            settings.item_features_path,
            columns=["item_id", "album_id", "artist_id", "track_length_seconds"],
        )
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            s3.download_file(settings.s3_bucket, settings.listens_path.strip("/"), tmp_path)
            train = prepare_interactions_from_file(
                listens_path=tmp_path,
                item_features=item_features,
                history_start_days_ago=settings.history_start_days_ago,
                history_end_days_ago=settings.history_end_days_ago,
                min_item_interactions=settings.min_item_interactions,
            )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        uri = write_table(train, settings.s3_bucket, f"{settings.train_path}/part-00000.parquet")
        logger.info("Train written to %s (rows=%d)", uri, len(train))
        return {"train": f"s3://{settings.s3_bucket}/{settings.train_path}"}

    spark = create_spark_session(
        s3_endpoint=settings.s3_endpoint_url,
        s3_access_key=settings.s3_access_key,
        s3_secret_key=settings.s3_secret_key,
    )
    logger.info("Spark session created")

    try:
        return run_preprocessing(
            spark=spark,
            listens_uri=(
                f"s3a://{settings.s3_bucket}/"
                f"{settings.listens_path}"
            ),
            item_features_uri=(
                f"s3a://{settings.s3_bucket}/"
                f"{settings.item_features_path}"
            ),
            train_uri=(
                f"s3a://{settings.s3_bucket}/"
                f"{settings.train_path}"
            ),
            history_start_days_ago=(
                settings.history_start_days_ago
            ),
            history_end_days_ago=(
                settings.history_end_days_ago
            ),
            min_item_interactions=(
                settings.min_item_interactions
            ),
        )
    finally:
        if spark is not None:
            try:
                spark.stop()
            except Exception:
                logger.exception(
                    "Spark JVM already stopped; ignoring stop error"
                )


def generate_candidates(settings: Settings | None = None):
    """Обучает генераторы, объединяет их рекомендации и пишет кандидатов в S3"""
    settings = settings or Settings()
    spark = None

    try:
        if has_pyspark():
            spark = create_spark_session(
                s3_endpoint=settings.s3_endpoint_url,
                s3_access_key=settings.s3_access_key,
                s3_secret_key=settings.s3_secret_key,
            )
            logger.info("Spark session created")

            train_uri = (
                f"s3a://{settings.s3_bucket}/"
                f"{settings.train_path}"
            )
            logger.info("Reading train through Spark: %s", train_uri)
            train = spark.read.parquet(train_uri)
            logger.info("Train rows: %d", train.count())
            logger.info(
                "Train partitions: %d",
                train.rdd.getNumPartitions(),
            )
            train = train.toPandas()
        else:
            logger.info("Reading train through boto3/pandas: s3://%s/%s", settings.s3_bucket, settings.train_path)
            train = read_table(
                settings.s3_bucket,
                str(settings.train_path),
                columns=["uid", "item_id", "timestamp", "album_id", "artist_id"],
            )

        logger.info(
            "Loaded train rows=%d",
            len(train)
        )

        import gc

        users = train["uid"].dropna().unique()

        item_cols = [
            column
            for column in ["item_id", "album_id", "artist_id"]
            if column in train.columns
        ]

        items = (
            train[item_cols]
            .drop_duplicates("item_id")
        )

        # Обучаем и применяем генераторы по одному, освобождая память после каждого
        model_builders = [
            ("popular", lambda: PopularRecommender().fit(train)),
            (
                "als",
                lambda: ALSRecommender(
                    factors=64,
                    random_state=settings.random_state,
                    iterations=3,
                ).fit(train),
            ),
            (
                "album_artist",
                lambda: AlbumArtistRecommender(
                    max_history_items=50,
                ).fit(train, items),
            ),
            (
                "interactions_item_knn",
                lambda: InteractionItemKNNRecommender(
                    batch_size=64,
                ).fit(train),
            ),
        ]

        all_recs = []
        for model_name, build_fn in model_builders:
            logger.info("Fitting generator: %s", model_name)
            model = build_fn()
            # Соберём рекомендации для каждой модели
            recs = model.recommend(users, n_recommendations=settings.top_k_candidates)
            recs["uid"] = recs["uid"].astype("int32")
            recs["item_id"] = recs["item_id"].astype("int32")
            recs["score"] = recs["score"].astype("float32")
            recs["rank"] = recs["rank"].astype("int16")
            # Добавим поле source (как в уроке 4)
            recs["source"] = model_name
            logger.info("Generator %s produced rows=%d", model_name, len(recs))
            all_recs.append(recs)
            del model
            gc.collect()

        del train, items
        gc.collect()

        candidates = merge_candidates(all_recs)
        del all_recs
        gc.collect()

        logger.info("Merged candidates rows=%d", len(candidates))

        return write_table(
            candidates,
            settings.s3_bucket,
            str(settings.candidates_path),
        )

    finally:
        if spark is not None:
            try:
                spark.stop()
            except Exception as exc:
                logger.warning(
                    "Could not stop Spark cleanly: %s",
                    exc,
                )


def build_ranker_features(settings: Settings | None = None):
    """Строит таблицу признаков ранжировщика и сохраняет её в S3"""
    import gc

    settings = settings or Settings()

    # Читаем таблицы по очереди, чтобы не держать train, likes и candidates в RAM одновременно
    train = read_table(
        settings.s3_bucket,
        str(settings.train_path),
        columns=["uid", "item_id", "timestamp", "day", "track_length_seconds", "album_id", "artist_id"],
    )
    train_stats = compute_train_history_stats(
        train=train,
        popularity_window_days=settings.popularity_window_days,
    )
    del train
    gc.collect()

    likes = read_table(
        settings.s3_bucket,
        str(settings.likes_path),
        columns=["uid", "item_id", "timestamp"],
    )
    user_artist_likes = compute_user_artist_likes(
        likes=likes,
        items=train_stats["items"],
        max_train_ts=train_stats["max_train_ts"],
    )
    del likes
    gc.collect()

    candidates = read_table(
        settings.s3_bucket,
        str(settings.candidates_path),
    )
    table = attach_ranker_features(
        candidates=candidates,
        train_stats=train_stats,
        user_artist_likes=user_artist_likes,
    )
    del candidates, train_stats, user_artist_likes
    gc.collect()

    logger.info(
        "Ranker table built: rows=%d, columns=%d, memory=%.2f MB",
        len(table),
        len(table.columns),
        table.memory_usage(deep=True).sum() / 1024**2,
    )

    return write_table(
        table,
        settings.s3_bucket,
        str(settings.ranker_table_path),
    )


def rerank_candidates(settings: Settings | None = None):
    """Загружает модель, ранжирует кандидатов и публикует рекомендации"""
    settings = settings or Settings()

    model = load_pickle(
        settings.s3_bucket,
        str(settings.model_path),
    )

    features = load_json(
        settings.s3_bucket,
        str(settings.model_features_path),
    )

    needed_cols = list(dict.fromkeys(["uid", "item_id"] + list(features)))
    table = read_table(
        settings.s3_bucket,
        str(settings.ranker_table_path),
        columns=needed_cols,
    )

    embedding = (
        settings.embedding_col
        if settings.use_embeddings
        else None
    )

    recs = rerank(
        model,
        table,
        features,
        settings.top_k_final,
        settings.model_type,
        embedding,
    )

    logger.info("Published recommendations rows=%d, users=%d", len(recs), recs["uid"].nunique())

    return write_table(
        recs,
        settings.s3_bucket,
        str(settings.published_recs_path),
    )
