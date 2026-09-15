"""Построение признаков и target для обучения/инференса ранжировщика."""

import pandas as pd

ITEM_COLUMNS = [
    "item_id", "track_length_seconds", "album_id", "artist_id", "item_embedding"
]


def build_ranker_table(
    candidates: pd.DataFrame,
    train: pd.DataFrame,
    likes: pd.DataFrame,
    popularity_window_days: int = 30,
) -> pd.DataFrame:
    """Добавляет item/user/history-признаки к кандидатам."""
    item_cols = [column for column in ITEM_COLUMNS if column in train.columns]
    items = train[item_cols].drop_duplicates("item_id")
    result = candidates.merge(items, on="item_id", how="left")

    # Реализуйте логику расчета дополнительных признаков
    # (переиспользуйте свой код из jupyter-notebook 4 урока)
    
    # your code is here ╰( ͡° ͜ʖ ͡° )つ▬▬ι═══════  bzzzzzzzzzz
    return result
