"""Применение обученной модели ранжирования к пулу кандидатов"""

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
    """Считает score модели и возвращает топ-K объектов каждого пользователя"""
    if k <= 0:
        raise ValueError("K должен быть положительным")

    missing = set(feature_columns) - set(candidates.columns)
    if missing:
        raise ValueError(f"Не найдены признаки модели: {sorted(missing)}")

    result = candidates[["uid", "item_id"]].copy()

    # Считаем предсказания батчами по 500 тыс. строк, чтобы не раздувать RAM в воркере Airflow
    batch_size = 500_000
    scores_parts = []
    for start in range(0, len(candidates), batch_size):
        chunk = candidates.iloc[start : start + batch_size]
        pool_args = {"data": chunk[feature_columns]}
        if embedding_col:
            pool_args["embedding_features"] = [embedding_col]
        pool = Pool(**pool_args)
        if model_type == "ranker":
            scores_parts.append(model.predict(pool))
        elif model_type == "classifier":
            scores_parts.append(model.predict_proba(pool)[:, 1])
        else:
            raise ValueError(f"Неизвестный model_type: {model_type}")

    import numpy as np
    result["ranker_score"] = np.concatenate(scores_parts) if scores_parts else np.array([], dtype=float)

    result = result.sort_values(
        ["uid", "ranker_score", "item_id"], ascending=[True, False, True]
    )
    result["rank"] = result.groupby("uid").cumcount() + 1
    return result.loc[
        result["rank"] <= k,
        ["uid", "item_id", "rank", "ranker_score"],
    ]
