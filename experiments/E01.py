"""Регрессия ожидаемой ценности действия на базовых признаках."""
from catboost import CatBoostRegressor

FEATURES = ["pctr", "price", "item_age_days", "category", "location_id"]
PARAMS = dict(
    loss_function="RMSE", iterations=600, depth=7, learning_rate=0.05,
    random_seed=42, thread_count=4, cat_features=["category", "location_id"],
    allow_writing_files=False, verbose=100,
)


def predict(train, target, valid):
    train = train.copy()
    valid = valid.copy()
    for frame in (train, valid):
        for name in PARAMS["cat_features"]:
            frame[name] = frame[name].astype("string").fillna("unknown").astype(str)
    model = CatBoostRegressor(**PARAMS)
    model.fit(train, target)
    return model.predict(valid)
