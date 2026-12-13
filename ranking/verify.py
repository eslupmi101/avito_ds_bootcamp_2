"""Независимый пересчёт по сохранённым прогнозам без импорта кода модели."""
import argparse
import json
import math
from collections import defaultdict

import numpy as np
import pandas as pd

from .common import DATA, KEY, ROOT, digest, paths, read_days, save, validate_scores


def align(truth, predictions):
    if list(predictions.columns) != KEY + ["score"] or len(predictions) != len(truth):
        raise ValueError("Неверная схема или число строк")
    merged = truth.merge(predictions, on=KEY, how="left", validate="one_to_one", sort=False)
    return validate_scores(merged.score, len(truth))


def reference(truth, scores):
    groups = defaultdict(list)
    for (search, item, target), score in zip(
        truth[KEY + ["target"]].itertuples(index=False, name=None), scores, strict=True
    ):
        groups[search].append((-score, item, target))

    def dcg(labels):
        return sum(y / math.log2(i + 2) for i, y in enumerate(labels[:10]))

    results = {}
    for search, rows in groups.items():
        labels = sorted((r[2] for r in rows), reverse=True)
        if labels[0]:
            results[search] = dcg([r[2] for r in sorted(rows)]) / dcg(labels)
    if not results:
        raise ValueError("Нет выдач с действием")
    return pd.Series(results)


def checked_run(experiment, run, truth, data_hash):
    report, artifacts = paths(experiment, run)
    meta = json.loads((report / "metrics.json").read_text())
    file = artifacts / "predictions.parquet"
    expected = dict(experiment=experiment, run=run, data_sha256=data_hash,
                    predictions_sha256=digest(file), train_days=[0, 1, 2],
                    valid_day=3, rows=len(truth))
    for key, value in expected.items():
        if meta[key] != value:
            raise ValueError(f"{experiment}: расхождение {key}")
    for source in (f"experiments/{experiment}.py", f"research/{experiment}.md",
                   "ranking/common.py", "ranking/run.py"):
        if meta["code_sha256"][source] != digest(ROOT / source):
            raise ValueError(f"Изменён {source} после запуска")
    scores = align(truth, pd.read_parquet(file))
    values = reference(truth, scores)
    if len(values) != meta["groups"] or not math.isclose(values.mean(), meta["ndcg10"], abs_tol=1e-10):
        raise ValueError("Не совпадают заявленные метрики")
    if experiment == "E00" and not np.array_equal(scores, truth.pctr.to_numpy()):
        raise ValueError("E00 должен точно воспроизводить pctr")
    return values


def compare(candidate, control, contacts):
    diff = candidate - control
    if diff.isna().any():
        raise ValueError("Наборы выдач различаются")
    rng = np.random.default_rng(42)
    values = diff.to_numpy()
    samples = [rng.choice(values, len(values)).mean() for _ in range(2000)]
    slices = {}
    for name, mask in (("contact", diff.index.isin(contacts)),
                       ("open_only", ~diff.index.isin(contacts))):
        if mask.any():
            slices[name] = dict(groups=int(mask.sum()), delta=float(diff[mask].mean()))
    return dict(ndcg10=float(candidate.mean()), control_ndcg10=float(control.mean()),
                delta=float(diff.mean()), ci95=np.quantile(samples, [.025, .975]).tolist(),
                groups=len(diff), slices=slices)


def verify(experiment, run, control=None):
    report, _ = paths(experiment, run)
    truth = read_days([], [3])
    data_hash = digest(DATA)
    candidate = checked_run(experiment, run, truth, data_hash)
    base = reference(truth, truth.pctr)
    if len(base) != 5938 or abs(base.mean() - .26206) > .00001:
        raise ValueError("Не воспроизведён ориентир дня 3")
    if control:
        base = checked_run(*control, truth, data_hash)
    contacts = truth.loc[truth.target.eq(3), "search_id"].unique()
    result = compare(candidate, base, contacts)
    result.update(experiment=experiment, run=run, control=control or "pctr",
                  verifier_sha256=digest(ROOT / "ranking/verify.py"))
    checks = report / "checks.json"
    if checks.exists():
        prior = json.loads(checks.read_text())
        # A reviewed revision can change the verifier without changing the numbers.
        if {**prior, "verifier_sha256": result["verifier_sha256"]} != result:
            raise ValueError("Повторная проверка не совпадает с checks.json")
        print("Результаты воспроизведены. Предыдущий файл сохранён.")
    else:
        save(checks, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("run")
    parser.add_argument("--control", nargs=2, metavar=("ID", "RUN"))
    args = parser.parse_args()
    verify(args.experiment, args.run, args.control)
