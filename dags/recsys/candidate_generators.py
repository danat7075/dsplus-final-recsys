"""Утилиты объединения кандидатов из нескольких рекомендателей"""

import pandas as pd

REQUIRED_COLUMNS = {"uid", "item_id", "score", "rank", "source"}


def merge_candidates(candidate_tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Объединяет выдачи моделей и создаёт признаки источников кандидата

    Один объект может прийти из нескольких моделей. В результате остаётся одна
    строка на пару ``uid — item_id`` с лучшим скором/рангом и отдельными признаками
    каждого источника
    """
    if not candidate_tables:
        raise ValueError("Список таблиц кандидатов пуст")

    combined = pd.concat(candidate_tables, ignore_index=True)
    missing = REQUIRED_COLUMNS - set(combined.columns)
    if missing:
        raise ValueError(f"В кандидатах отсутствуют колонки: {sorted(missing)}")

    sources_list = sorted(combined["source"].dropna().astype(str).unique())

    base = combined.groupby(["uid", "item_id"], as_index=False).agg(
        best_candidate_score=("score", "max"),
        best_source_rank=("rank", "min"),
    )

    for source in sources_list:
        part = combined.loc[
            combined["source"] == source,
            ["uid", "item_id", "score", "rank"],
        ].drop_duplicates(["uid", "item_id"])
        part = part.rename(
            columns={"score": f"score_{source}", "rank": f"rank_{source}"}
        )
        part[f"is_from_{source}"] = 1
        base = base.merge(part, on=["uid", "item_id"], how="left")
        base[f"is_from_{source}"] = (
            base[f"is_from_{source}"].fillna(0).astype("int8")
        )

    flag_cols = [f"is_from_{source}" for source in sources_list]
    base["n_sources"] = base[flag_cols].sum(axis=1).astype("int8")

    # Векторно собираем строку sources через битовую маску (без медленного groupby.agg(lambda))
    mask = 0
    for idx, col in enumerate(flag_cols):
        mask = mask + base[col].astype("int32") * (1 << idx)
    mask_to_label = {
        m: ",".join(sources_list[i] for i in range(len(sources_list)) if (m >> i) & 1)
        for m in range(1, 1 << len(sources_list))
    }
    base["sources"] = mask.map(mask_to_label)

    return base
