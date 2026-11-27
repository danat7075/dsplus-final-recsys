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

    # Рассчитаем дополнительные признаки аналогично ноутбуку из урока 4
    max_day = train["day"].max()
    last_30d = train[train["day"] > max_day - popularity_window_days]

    item_users_30d = last_30d.groupby("item_id")["uid"].nunique()
    result["item_unique_users_last_30d"] = (
        result["item_id"].map(item_users_30d).fillna(0).astype(int)
    )

    item_users_all = train.groupby("item_id")["uid"].nunique()
    result["item_unique_users_all_time"] = (
        result["item_id"].map(item_users_all).fillna(0).astype(int)
    )

    if "artist_id" in train.columns:
        artist_users_all = train.groupby("artist_id")["uid"].nunique()
        result["artist_unique_users_all_time"] = (
            result["artist_id"].map(artist_users_all).fillna(0).astype(int)
        )
    else:
        result["artist_unique_users_all_time"] = 0

    # Лайки фильтруем строго до конца train-окна, чтобы не было утечки
    likes_hist = likes.copy()
    if "timestamp" in likes_hist.columns and "timestamp" in train.columns:
        likes_hist = likes_hist[likes_hist["timestamp"] <= train["timestamp"].max()]

    if "artist_id" in items.columns:
        likes_with_artist = likes_hist.merge(
            items[["item_id", "artist_id"]], on="item_id", how="inner"
        )
        user_artist_likes = (
            likes_with_artist.groupby(["uid", "artist_id"], as_index=False)["item_id"]
            .nunique()
            .rename(columns={"item_id": "liked_tracks_by_artist_before"})
        )
        result = result.merge(user_artist_likes, on=["uid", "artist_id"], how="left")
        result["liked_tracks_by_artist_before"] = (
            result["liked_tracks_by_artist_before"].fillna(0).astype("int32")
        )
    else:
        result["liked_tracks_by_artist_before"] = 0

    user_unique_items = train.groupby("uid")["item_id"].nunique()
    result["unique_listened_tracks_before"] = (
        result["uid"].map(user_unique_items).fillna(0).astype("int32")
    )

    # Заполняем пропуски в скорах и рангах генераторов так же, как в уроке 4
    for col in result.columns:
        if col.startswith("score_"):
            result[col] = result[col].fillna(0.0).astype("float32")
        elif col.startswith("rank_"):
            result[col] = result[col].fillna(200).astype("int16")

    return result
