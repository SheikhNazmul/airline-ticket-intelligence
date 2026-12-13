import json

from train import train_all


def test_training_produces_artifacts_and_sane_metrics(tmp_path):
    metrics = train_all(models_dir=tmp_path)
    for name in ("demand_model.joblib", "price_model.joblib", "noshow_model.joblib"):
        assert (tmp_path / name).exists()
    assert metrics["demand"]["mae_passengers"] < 20
    assert metrics["pricing"]["mae_bdt"] < 2500
    assert metrics["no_show"]["roc_auc"] > 0.65
    json.dumps(metrics)  # must be JSON-serialisable
