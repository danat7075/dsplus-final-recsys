"""Построение признаков и target для обучения/инференса ранжировщика."""

import pandas as pd

ITEM_COLUMNS = [
    "item_id", "track_length_seconds", "album_id", "artist_id", "item_embedding"
]


def compute_train_history_stats(
    train: pd.DataFrame,
    popularity_window_days: int = 30,
) -> dict:
    """Считает исторические агрегаты по train-окну (можно вызывать до загрузки кандидатов)."""
    item_cols = [column for column in ITEM_COLUMNS if column in train.columns]
    items = train[item_cols].drop_duplicates("item_id").copy()

    max_day = int(train["day"].max())
    max_train_ts = int(train["timestamp"].max()) if "timestamp" in train.columns else None

    last_30d = train[train["day"] > max_day - popularity_window_days]
    item_users_30d = last_30d.groupby("item_id")["uid"].nunique()
    item_users_all = train.groupby("item_id")["uid"].nunique()
    artist_users_all = (
        train.groupby("artist_id")["uid"].nunique()
        if "artist_id" in train.columns
        else None
    )
    user_unique_items = train.groupby("uid")["item_id"].nunique()

    return {
        "items": items,
        "max_train_ts": max_train_ts,
        "item_users_30d": item_users_30d,
        "item_users_all": item_users_all,
        "artist_users_all": artist_users_all,
        "user_unique_items": user_unique_items,
    }


def compute_user_artist_likes(
    likes: pd.DataFrame,
    items: pd.DataFrame,
    max_train_ts: int | None = None,
) -> pd.DataFrame | None:
    """Считает число лайков пользователя по исполнителю строго до конца train-окна."""
    if "artist_id" not in items.columns:
        return None
    likes_hist = likes
    if max_train_ts is not None and "timestamp" in likes_hist.columns:
        likes_hist = likes_hist[likes_hist["timestamp"] <= max_train_ts]

    likes_with_artist = likes_hist.merge(
        items[["item_id", "artist_id"]], on="item_id", how="inner"
    )
    return (
        likes_with_artist.groupby(["uid", "artist_id"], as_index=False)["item_id"]
        .nunique()
        .rename(columns={"item_id": "liked_tracks_by_artist_before"})
    )


def attach_ranker_features(
    candidates: pd.DataFrame,
    train_stats: dict,
    user_artist_likes: pd.DataFrame | None,
) -> pd.DataFrame:
    """Присоединяет каталожные и исторические признаки к кандидатам и заполняет пропуски."""
    result = candidates.drop(columns=["sources"], errors="ignore").merge(
        train_stats["items"], on="item_id", how="left"
    )

    result["item_unique_users_last_30d"] = (
        result["item_id"].map(train_stats["item_users_30d"]).fillna(0).astype("int32")
    )
    result["item_unique_users_all_time"] = (
        result["item_id"].map(train_stats["item_users_all"]).fillna(0).astype("int32")
    )

    if train_stats["artist_users_all"] is not None:
        result["artist_unique_users_all_time"] = (
            result["artist_id"].map(train_stats["artist_users_all"]).fillna(0).astype("int32")
        )
    else:
        result["artist_unique_users_all_time"] = 0

    if user_artist_likes is not None:
        result = result.merge(user_artist_likes, on=["uid", "artist_id"], how="left")
        result["liked_tracks_by_artist_before"] = (
            result["liked_tracks_by_artist_before"].fillna(0).astype("int32")
        )
    else:
        result["liked_tracks_by_artist_before"] = 0

    result["unique_listened_tracks_before"] = (
        result["uid"].map(train_stats["user_unique_items"]).fillna(0).astype("int32")
    )

    for col in result.columns:
        if col.startswith("score_"):
            result[col] = result[col].fillna(0.0).astype("float32")
        elif col.startswith("rank_"):
            result[col] = result[col].fillna(200).astype("int16")

    return result


def build_ranker_table(
    candidates: pd.DataFrame,
    train: pd.DataFrame,
    likes: pd.DataFrame,
    popularity_window_days: int = 30,
) -> pd.DataFrame:
    """Добавляет item/user/history-признаки к кандидатам."""
    train_stats = compute_train_history_stats(
        train=train,
        popularity_window_days=popularity_window_days,
    )
    user_artist_likes = compute_user_artist_likes(
        likes=likes,
        items=train_stats["items"],
        max_train_ts=train_stats["max_train_ts"],
    )
    return attach_ranker_features(
        candidates=candidates,
        train_stats=train_stats,
        user_artist_likes=user_artist_likes,
    )
