"""Применение обученной модели ранжирования к пулу кандидатов."""

import pandas as pd
from catboost import Pool


def rerank(
    model,
    candidates: pd.DataFrame,
    feature_columns: list[str],
    k: int = 20,
    model_type: str = "classifier",
    embedding_col: str | None = None,
) -> pd.DataFrame:
    """Считает score модели и возвращает top-k объектов каждого пользователя."""
    if k <= 0:
        raise ValueError("k должен быть положительным")

    missing = set(feature_columns) - set(candidates.columns)
    if missing:
        raise ValueError(f"Не найдены признаки модели: {sorted(missing)}")

    pool_args = {"data": candidates[feature_columns]}
    if embedding_col:
        pool_args["embedding_features"] = [embedding_col]

    pool = Pool(**pool_args)
    result = candidates[["uid", "item_id"]].copy()
    if model_type == "ranker":
        result["ranker_score"] = model.predict(pool)
    elif model_type == "classifier":
        result["ranker_score"] = model.predict_proba(pool)[:, 1]
    else:
        raise ValueError(f"Неизвестный model_type: {model_type}")

    result = result.sort_values(
        ["uid", "ranker_score", "item_id"], ascending=[True, False, True]
    )
    result["rank"] = result.groupby("uid").cumcount() + 1
    return result.loc[
        result["rank"] <= k,
        ["uid", "item_id", "rank", "ranker_score"],
    ]
