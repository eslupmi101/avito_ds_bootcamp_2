"""Запуск из корня проекта через python -m ranking.run E00."""
import argparse
import importlib
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

import numpy as np

from .common import DATA, KEY, ROOT, digest, paths, read_days, save, validate_scores


def ndcg(frame):
    def dcg(column):
        ordered = frame.sort_values([column, "item_id"], ascending=[False, True])
        position = ordered.groupby("search_id").cumcount()
        gain = ordered.target.where(position < 10, 0) / np.log2(position + 2)
        return gain.groupby(ordered.search_id).sum()

    ideal = dcg("target")
    if not ideal.gt(0).any():
        raise ValueError("Нет выдач с действием")
    return (dcg("score") / ideal[ideal > 0]).dropna()


def execute(experiment, run):
    report, artifacts = paths(experiment, run)
    if report.exists() or artifacts.exists():
        raise FileExistsError("Метка занята. Выберите новый run")
    start = perf_counter()
    module = importlib.import_module(f"experiments.{experiment}")
    features = module.FEATURES
    if "target" in features or "day" in features:
        raise ValueError("target и day зарезервированы")
    sources = [ROOT / f"experiments/{experiment}.py", ROOT / f"research/{experiment}.md",
               ROOT / "ranking/common.py", ROOT / "ranking/run.py"]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    frame = read_days(features, [0, 1, 2, 3])
    valid = frame.day.eq(3)
    train_x = frame.loc[~valid, features].reset_index(drop=True)
    train_y = frame.loc[~valid, "target"].reset_index(drop=True)
    valid_x = frame.loc[valid, features].reset_index(drop=True)
    result = frame.loc[valid, KEY + ["target"]].reset_index(drop=True)
    del frame
    result["score"] = validate_scores(module.predict(train_x, train_y, valid_x), len(result))
    metric = ndcg(result)
    artifacts.mkdir(parents=True)
    file = artifacts / "predictions.parquet"
    result[KEY + ["score"]].to_parquet(file, index=False)
    report.mkdir(parents=True)
    save(report / "metrics.json", dict(
        experiment=experiment, run=run, train_days=[0, 1, 2], valid_day=3,
        features=features, params=module.PARAMS, rows=len(result), groups=len(metric),
        ndcg10=float(metric.mean()), seconds=round(perf_counter()-start, 3),
        python=platform.python_version(),
        packages={p: version(p) for p in ("pandas", "numpy", "pyarrow", "catboost")},
        data_sha256=digest(DATA), code_sha256=hashes, predictions_sha256=digest(file),
    ))
    print(f"{experiment} {run} NDCG@10 = {metric.mean():.9f} | {report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--run", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()
    execute(args.experiment, args.run)
