"""Построить прогнозы выбранного эксперимента для data/test.csv."""

import argparse
import importlib
from pathlib import Path

import pandas as pd

from .common import DATA, KEY, ROOT, read_days, validate_scores

TEST = ROOT / "data/test.csv"


def read_test(features):
    columns = list(dict.fromkeys(KEY + ["day"] + features))
    chunks = pd.read_csv(
        TEST,
        usecols=columns,
        dtype=dict.fromkeys(KEY, "string"),
        chunksize=200_000,
    )
    frame = pd.concat(list(chunks), ignore_index=True)
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError("В test.csv есть пропуск или повтор ключа")
    return frame


def execute(experiment, output, csv_output=None, force=False):
    module = importlib.import_module(f"experiments.{experiment}")
    features = module.FEATURES
    if "target" in features or "day" in features:
        raise ValueError("target и day зарезервированы")

    train_days = sorted(pd.read_csv(DATA, usecols=["day"]).day.unique().tolist())
    train = read_days(features, train_days)
    test = read_test(features)
    train_x = train[features].reset_index(drop=True)
    train_y = train["target"].reset_index(drop=True)
    test_x = test[features].reset_index(drop=True)
    scores = validate_scores(module.predict(train_x, train_y, test_x), len(test))

    result = test[KEY].copy()
    result["score"] = scores
    output = Path(output)
    csv_output = Path(csv_output) if csv_output else None
    destinations = [output] + ([csv_output] if csv_output else [])
    if not force and any(path.exists() for path in destinations):
        raise FileExistsError("Файл результата уже существует. Выберите новый путь или --force")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output, index=False)
    if csv_output:
        csv_output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(csv_output, index=False)
    print(f"{experiment}: {len(result)} прогнозов для test.csv")
    print(f"parquet: {output}")
    if csv_output:
        print(f"csv: {csv_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--csv-output", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    execute(args.experiment, args.output, args.csv_output, args.force)
