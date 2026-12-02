"""In the completed MS1 notebook kernel: %run -i graph-rag/scripts/export_podium.py"""
import json
import os
import tempfile
from pathlib import Path

import joblib


def export_podium(ns, destination):
    name = ns["inference_model_name"]
    run = ns["inference_bundle"]
    inputs = run["inputs"]
    features = list(inputs["features"])
    candidates = ns["feature_candidates"]
    records = candidates[["raceId", "driverId", "circuitId", "date", "positionOrder", *features]].merge(
        ns["drivers_clean"][["driverId", "forename", "surname"]], on="driverId", validate="many_to_one"
    ).merge(ns["races_clean"][["raceId", "name"]], on="raceId", validate="many_to_one")
    records["driver"] = records.pop("forename") + " " + records.pop("surname")
    records = records.rename(columns={"name": "race"})
    bounds = {k: [float(records[k].min()), float(records[k].max())] for k in features}
    meta = dict(model=name, features=features, bounds=bounds, threshold=float(run["threshold"]),
                global_shap=ns["xai_shap_summaries"][name].sort_values(ascending=False).to_dict())
    # Reference predictions are held separately from the E3 inputs.
    ids = ns["model_df"].loc[inputs["rows"]["Test"], ["raceId", "driverId"]].copy()
    ids["ms1_probability"] = run["probs"]["Test"].reshape(-1)
    records = records.merge(ids, on=["raceId", "driverId"], how="left", validate="one_to_one")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Choose a new PODIUM_MODEL_DIR; {destination} already exists.")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        if name == "Neural network":
            run["model"].save(stage / "model.keras")
        else:
            joblib.dump(run["model"], stage / "model.joblib", compress=3)
        joblib.dump((inputs["imputer"], inputs["scaler"], ns["xai_background"]),
                    stage / "preprocessing.joblib")
        records.to_pickle(stage / "records.pkl")
        (stage / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf8")
        stage.rename(destination)
    print(f"Exported {name} to {destination.resolve()}")


if __name__ == "__main__":
    if "xai_shap_summaries" not in globals():
        raise SystemExit("Run this script with %run -i in the completed Milestone 1 notebook kernel.")
    export_podium(globals(), Path(os.environ.get("PODIUM_MODEL_DIR", "graph-rag/data/podium")))

