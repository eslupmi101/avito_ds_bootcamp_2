"""Контрольный прогноз из готового скора открытия."""
FEATURES = ["pctr"]
PARAMS = {}


def predict(train, target, valid):
    return valid["pctr"]
