from pathlib import Path
import re
import pandas as pd
from catboost import CatBoostRanker, Pool

path = Path("data")

types = {"search_id": str, "item_id": str}

train = pd.read_csv(path / "train.csv.gz", dtype=types)
test = pd.read_csv(path / "test.csv.gz", dtype=types)
sample = pd.read_csv(path / "sample_submission.csv", dtype=types)

train = train.sort_values("search_id").reset_index(drop=True)

features = [
    c for c in train.columns
    if c not in ["target", "search_id", "item_id", "day", "query", "title"]
]

cats = ["category", "location_id"]
tables = []

print("Подготовка данных")

for df in [train, test]:
    x = df[features].copy()

    for c in ["price", "item_age_days", "pctr"]:
        group = df.groupby("search_id")[c]
        x[c + "_diff"] = df[c] - group.transform("median")
        x[c + "_rank"] = group.rank(pct=True)

    matches = []

    for q, t in zip(df["query"].fillna(""), df["title"].fillna("")):
        q = set(re.findall(r"\w+", q.lower().replace("ё", "е")))
        t = set(re.findall(r"\w+", t.lower().replace("ё", "е")))
        matches.append(len(q & t) / max(len(q), 1))

    x["word_match"] = matches
    x["price_user_diff"] = df["price_vs_user_logcat_median_7d"].abs()

    for c in cats:
        x[c] = x[c].astype(str)

    for c in x.columns:
        if c not in cats:
            x[c] = x[c].astype("float32")

    tables.append(x)

x_train = tables[0]
x_test = tables[1]

train_rows = train["day"] < 4
positive = train.groupby("search_id")["target"].transform("max") > 0
valid_rows = (train["day"] == 4) & positive

train_pool = Pool(
    x_train[train_rows],
    label=train.loc[train_rows, "target"],
    group_id=train.loc[train_rows, "search_id"],
    cat_features=cats,
)

valid_pool = Pool(
    x_train[valid_rows],
    label=train.loc[valid_rows, "target"],
    group_id=train.loc[valid_rows, "search_id"],
    cat_features=cats,
)

params = {
    "loss_function": "YetiRank",
    "eval_metric": "NDCG:top=10;type=Base",
    "iterations": 2000,
    "learning_rate": 0.05,
    "depth": 6,
    "random_seed": 42,
    "thread_count": 4,
    "allow_writing_files": False,
}

print("Обучение с валидацией")

model = CatBoostRanker(**params)
model.fit(
    train_pool,
    eval_set=valid_pool,
    early_stopping_rounds=100,
    use_best_model=True,
    verbose=100,
)

params["iterations"] = model.tree_count_
print("Количество деревьев:", params["iterations"])

del train_pool, valid_pool

full_pool = Pool(
    x_train,
    label=train["target"],
    group_id=train["search_id"],
    cat_features=cats,
)

print("Обучение на всех данных")

model = CatBoostRanker(**params)
model.fit(full_pool, verbose=100)

pred = test[["search_id", "item_id"]].copy()
pred["score"] = model.predict(Pool(x_test, cat_features=cats))

submission = sample[["search_id", "item_id"]].merge(
    pred,
    on=["search_id", "item_id"],
    how="left",
)

submission.to_csv(path / "submission.csv", index=False)

print("Готово, submission.csv сохранён")
