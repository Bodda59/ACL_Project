import json

from pathlib import Path
import runpy
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from acl_ms3.llm.providers import ApiError
from acl_ms3.podium import PodiumModel, explain_prediction, validate_row


@pytest.fixture(params=["Logistic regression", "Random forest"])
def bundle(tmp_path, request):
    # Small independent fixtures exercise serialization and real SHAP, never shipped for inference.
    features = ["driver_podium_last5", "grid", "year"]
    raw = pd.DataFrame([[0, 12, 2022], [0.25, 9, 2022], [0.75, 3, 2023], [1, 1, 2023]],
                       columns=features)
    imputer = SimpleImputer(strategy="median").fit(raw)
    x = imputer.transform(raw)
    scaler = StandardScaler().fit(x)
    if request.param == "Random forest":
        model = RandomForestClassifier(n_estimators=8, random_state=42).fit(x, [0, 0, 1, 1])
        expected = model.predict_proba(x)[2, 1]
    else:
        model = LogisticRegression().fit(scaler.transform(x), [0, 0, 1, 1])
        expected = model.predict_proba(scaler.transform(x))[2, 1]
    candidates = raw.assign(raceId=[1, 2, 3, 4], driverId=7, circuitId=2,
                            date="2023-05-15", positionOrder=8)
    script = Path(__file__).resolve().parents[2] / "scripts/export_podium.py"
    export = runpy.run_path(str(script))["export_podium"]
    export({
        "inference_model_name": request.param,
        "inference_bundle": {"model": model, "threshold": float(expected),
                             "probs": {"Test": np.array([expected])},
                             "inputs": {"features": features, "scaler": scaler, "imputer": imputer,
                                        "rows": {"Test": [2]}}},
        "feature_candidates": candidates, "model_df": candidates,
        "drivers_clean": pd.DataFrame([dict(driverId=7, forename="Test", surname="Driver")]),
        "races_clean": pd.DataFrame({"raceId": [1, 2, 3, 4], "name": ["A", "B", "Test GP", "D"]}),
        "xai_background": pd.DataFrame(x, columns=features),
        "xai_shap_summaries": {request.param: pd.Series({"grid": 0.2})},
    }, tmp_path / "bundle")
    return PodiumModel(tmp_path / "bundle"), raw.iloc[2].to_dict(), expected


def test_prediction_with_history(bundle):
    model, values, expected = bundle
    queries = []

    class Graph:
        def run(self, query, params):
            queries.append(params)
            assert "race.date < date($before_date)" in query
            return [{"Podiums": 2}]

    def chat(model_id, messages):
        context = json.loads(messages[1]["content"])
        assert context["features"] == values
        assert context["earlier_races"] == [{"Podiums": 2}] * 2
        assert "positionOrder" not in messages[1]["content"]
        assert context["global_mean_absolute_SHAP"] == model.meta["global_shap"]
        return {"text": "Explanation"}

    result = explain_prediction(model, values, "Test Driver", "Test GP", "test", Graph(), chat)
    assert result["probability"] == pytest.approx(expected)
    assert result["predicted_podium"]
    assert result["actual_finish"] == "P8"
    assert all(q["before_date"] == "2023-05-15" for q in queries)
    assert result["base_probability"] + sum(v for _, v in result["contributions"]) == pytest.approx(expected)


def test_offline_fallback(bundle):
    model, values, _ = bundle

    def unavailable(*args):
        raise ApiError("missing key")

    result = explain_prediction(model, values, "", "", "test", chat=unavailable)
    assert result["actual_finish"] is None
    assert result["explanation_error"] and "percentage points" in result["explanation"]


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), "1", 0.5, 11])
def test_invalid_grid(value):
    with pytest.raises(ValueError, match="grid"):
        validate_row({"grid": value}, {"grid": [1, 10]})

