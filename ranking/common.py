import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/train.csv"
KEY = ["search_id", "item_id"]


def paths(experiment, run):
    if not re.fullmatch(r"E[0-9]{2,}", experiment) or not re.fullmatch(r"[a-zA-Z0-9_-]+", run):
        raise ValueError("Ожидаются ID вида E00 и метка запуска из букв, цифр, '-' или '_'")
    return ROOT / "reports" / experiment / run, ROOT / "artifacts" / experiment / run


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, values):
    with path.open("x", encoding="utf-8") as f:
        json.dump(values, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def read_days(features, days):
    cols = list(dict.fromkeys(KEY + ["day", "target", "pctr"] + features))
    chunks = pd.read_csv(DATA, usecols=cols, dtype=dict.fromkeys(KEY, "string"),
                         chunksize=200_000, float_precision="round_trip")
    with chunks:
        frame = pd.concat([c.loc[c.day.isin(days)] for c in chunks], ignore_index=True)
    if set(frame.day) != set(days) or not frame.target.isin([0, 1, 3]).all():
        raise ValueError("Неполные дни или неверные метки")
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError("Пропуск или повтор ключа")
    if frame.groupby("search_id").day.nunique().max() != 1:
        raise ValueError("Выдача пересекает границу дней")
    return frame


def validate_scores(scores, count):
    values = np.asarray(scores)
    if values.shape != (count,) or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("Нужен один конечный числовой score на пару")
    return values.astype(float)
