"""Чтение и запись parquet/JSON/pickle артефактов в S3"""

import io
import json
import pickle
from typing import Any

import boto3
import pandas as pd
import pyarrow.parquet as pq
from airflow.models import Variable

import logging
logger = logging.getLogger(__name__)


def _read_parquet_bytes(raw_bytes: bytes, columns: list[str] | None = None) -> pd.DataFrame:
    """Читает parquet из байтов через ParquetFile (обходит баг PageIndex в pyarrow)."""
    pf = pq.ParquetFile(io.BytesIO(raw_bytes))
    return pf.read(columns=columns).to_pandas()

def get_s3_client():
    """Создаёт boto3 S3 client из Airflow Variables."""
    client_kwargs = {}

    access_key = Variable.get(
        "s3_access_key",
        default_var=None,
    )
    secret_key = Variable.get(
        "s3_secret_key",
        default_var=None,
    )
    endpoint_url = Variable.get(
        "s3_endpoint_url",
        default_var=None,
    )

    if access_key and secret_key:
        client_kwargs.update(
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
        )

    if endpoint_url:
        client_kwargs["endpoint_url"] = endpoint_url

    return boto3.client("s3", **client_kwargs)


def read_table(bucket: str, key: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Читает одиночный parquet или Spark parquet dataset из S3."""

    key = str(key).strip("/")
    s3 = get_s3_client()

    # Сначала проверяем одиночный объект
    try:
        response = s3.get_object(
            Bucket=bucket,
            Key=key,
        )

        logger.info(
            "Reading parquet object s3://%s/%s",
            bucket,
            key,
        )

        return _read_parquet_bytes(response["Body"].read(), columns=columns)

    except s3.exceptions.NoSuchKey:
        pass

    except Exception as exc:
        error_code = (
            getattr(exc, "response", {})
            .get("Error", {})
            .get("Code")
        )

        if error_code not in {"404", "NoSuchKey", "NotFound"}:
            raise

    # Если одиночного объекта нет, считаем key префиксом Spark dataset
    prefix = f"{key}/"

    paginator = s3.get_paginator("list_objects_v2")

    parquet_keys: list[str] = []

    for page in paginator.paginate(
        Bucket=bucket,
        Prefix=prefix,
    ):
        for obj in page.get("Contents", []):
            object_key = obj["Key"]

            if object_key.endswith(".parquet"):
                parquet_keys.append(object_key)

    if not parquet_keys:
        raise FileNotFoundError(
            f"Не найден parquet-файл или Spark dataset: "
            f"s3://{bucket}/{key}"
        )

    parquet_keys.sort()

    logger.info(
        "Reading Spark parquet dataset s3://%s/%s, files=%d",
        bucket,
        key,
        len(parquet_keys),
    )

    parts: list[pd.DataFrame] = []

    for parquet_key in parquet_keys:
        response = s3.get_object(
            Bucket=bucket,
            Key=parquet_key,
        )

        part = _read_parquet_bytes(response["Body"].read(), columns=columns)

        parts.append(part)

    return pd.concat(
        parts,
        ignore_index=True,
    )


def write_table(
    df: pd.DataFrame,
    bucket: str,
    key: str,
) -> str:
    buffer = io.BytesIO()

    df.to_parquet(
        buffer,
        index=False,
    )
    buffer.seek(0)

    s3 = get_s3_client()
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=buffer.getvalue(),
    )

    return f"s3://{bucket}/{key}"


def load_json(bucket: str, key: str) -> Any:
    s3 = get_s3_client()

    response = s3.get_object(
        Bucket=bucket,
        Key=key,
    )

    return json.loads(
        response["Body"].read().decode("utf-8")
    )


def load_pickle(bucket: str, key: str) -> Any:
    s3 = get_s3_client()

    response = s3.get_object(
        Bucket=bucket,
        Key=key,
    )

    return pickle.loads(
        response["Body"].read()
    )