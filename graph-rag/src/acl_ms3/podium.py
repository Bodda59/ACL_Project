"""Inference and probability-space explanations for the exported MS1 E3 model."""
import json
import math
import os
from contextlib import contextmanager
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from acl_ms3.config import DATA
from acl_ms3.llm import providers
from neo4j.exceptions import DriverError, Neo4jError

from acl_ms3.retrieval.pre_race import PRE_DRIVER_CIRCUIT, PRE_DRIVER_RECENT
from acl_ms3.understanding.gazetteer import normalise


def artifact_path():
    override = os.getenv("PODIUM_MODEL_DIR")
    if override:
        return Path(override)
    archive = DATA.parents[1] / "podium.zip"
    return archive if archive.is_file() else DATA / "podium"


def read_metadata(source):
    if source.suffix.lower() == ".zip" and source.is_file():
        try:
            with ZipFile(source) as archive:
                return json.loads(archive.read("podium/metadata.json"))
        except (BadZipFile, KeyError) as error:
            raise ValueError("The podium ZIP must contain podium/metadata.json.") from error
    return json.loads((source / "metadata.json").read_text(encoding="utf8"))


@contextmanager
def model_files(source, model_name):
    if source.is_dir():
        yield source
        return
    filename = "model.keras" if model_name == "Neural network" else "model.joblib"
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        with ZipFile(source) as archive:
            for name in (filename, "preprocessing.joblib", "records.pkl"):
                try:
                    (directory / name).write_bytes(archive.read("podium/" + name))
                except KeyError as error:
                    raise ValueError(f"The podium ZIP is missing podium/{name}.") from error
        yield directory


FRACTIONAL = {"driver_age", "driver_gp_points_before", "driver_podium_last5", "constructor_podium_last5"}


def input_errors(values, bounds, labels=None, flags=()):
    if set(values) - set(bounds):
        return ["Unexpected feature names: " + ", ".join(sorted(set(values) - set(bounds)))]
    errors = []
    for key, (lo, hi) in bounds.items():
        label = (labels or {}).get(key, key)
        v = values.get(key)
        if key in flags and v not in (0, 1):
            errors.append(f"Choose Yes or No for {label}.")
        elif not isinstance(v, Real) or not math.isfinite(v):
            errors.append(f"Enter a number for {label} (between {lo:g} and {hi:g}).")
        elif not lo <= v <= hi:
            errors.append(f"Enter a value between {lo:g} and {hi:g} for {label}.")
        elif key not in FRACTIONAL and not float(v).is_integer():
            errors.append(f"Enter a whole number for {label}.")
    return errors


def validate_row(values, bounds):
    errors = input_errors(values, bounds)
    if errors:
        raise ValueError(" ".join(errors))


class PodiumModel:
    def __init__(self, source):
        self.meta = read_metadata(source)
        self.features = self.meta["features"]
        self.name = self.meta["model"]
        with model_files(source, self.name) as directory:
            self._load(directory)

    def _load(self, directory):
        import joblib

        imputer, scaler, self.background = joblib.load(directory / "preprocessing.joblib")
        # MS1 fits a numeric median imputer and a standard scaler. Their fitted
        # statistics are portable across sklearn versions with different transform internals.
        if imputer.strategy != "median" or imputer.add_indicator or not (scaler.with_mean and scaler.with_std):
            raise ValueError("Unexpected preprocessing configuration in the MS1 bundle.")
        self.medians = imputer.statistics_
        self.mean = scaler.mean_
        self.scale = scaler.scale_
        if self.name == "Neural network":
            from tensorflow.keras.models import load_model
            self.model = load_model(directory / "model.keras", compile=False)
        else:
            self.model = joblib.load(directory / "model.joblib")
        self.records = pd.read_pickle(directory / "records.pkl")

    def predict_imputed(self, rows):
        rows = np.asarray(rows, dtype=float)
        if self.name != "Random forest":
            rows = (rows - self.mean) / self.scale
        if self.name == "Neural network":
            return self.model(rows, training=False).numpy().ravel()
        return self.model.predict_proba(rows)[:, 1]

    def score(self, values):
        import shap

        validate_row(values, self.meta["bounds"])
        raw = np.array([[values[key] for key in self.features]], dtype=float)
        row = pd.DataFrame(np.where(np.isnan(raw), self.medians, raw), columns=self.features)
        prob = float(self.predict_imputed(row)[0])
        attribution = None
        if self.name == "Random forest":
            tree = shap.TreeExplainer(self.model, data=self.background,
                                      feature_perturbation="interventional", model_output="probability")
            attribution = tree(row)[..., 1]
            if not np.isclose(attribution.base_values[0] + attribution.values.sum(), prob,
                              rtol=1e-4, atol=1e-5):
                attribution = None
        if attribution is None:
            explain = shap.Explainer(self.predict_imputed, shap.maskers.Independent(self.background),
                                     algorithm="permutation", feature_names=self.features, seed=42)
            attribution = explain(row)
        baseline = float(attribution.base_values[0])
        weights = dict(zip(self.features, map(float, attribution.values[0]), strict=True))
        if not np.isclose(baseline + sum(weights.values()), prob, rtol=1e-4, atol=1e-5):
            raise ValueError("Local SHAP contributions did not reconstruct the model probability.")
        threshold = self.meta["threshold"]
        return dict(probability=prob, threshold=threshold, predicted_podium=prob >= threshold,
                    base_probability=baseline, contributions=sorted(weights.items(), key=lambda x: -abs(x[1])))

    def find_record(self, driver, race, year):
        if not driver.strip() or not race.strip():
            return None
        candidates = self.records[self.records.year == year]
        candidates = candidates[(candidates.driver.map(normalise) == normalise(driver)) &
                                (candidates.race.map(normalise) == normalise(race))]
        return candidates.iloc[0] if len(candidates) == 1 else None


def graph_facts(graph, record):
    if graph is None or record is None:
        return []
    slots = {"driver_id": int(record.driverId), "circuit_id": int(record.circuitId),
             "before_date": str(record.date)[:10]}
    facts = []
    for template in (PRE_DRIVER_CIRCUIT, PRE_DRIVER_RECENT):
        rows = graph.run(template.cypher, template.params(slots))
        facts.extend(rows)
    return facts


def explain_prediction(model, values, driver, race, model_id, graph=None, chat=providers.chat):
    result = model.score(values)
    record = model.find_record(driver, race, values["year"])
    try:
        facts = graph_facts(graph, record)
    except (DriverError, Neo4jError):
        facts = []
    ranked = result["contributions"]
    up = [(k, v) for k, v in ranked if v > 0][:3]
    down = [(k, v) for k, v in ranked if v < 0][:3]
    context = dict(features=values, probability=result["probability"], threshold=result["threshold"],
                   predicted_podium=result["predicted_podium"], baseline=result["base_probability"],
                   strongest_positive=up, strongest_negative=down,
                   global_mean_absolute_SHAP=model.meta["global_shap"], earlier_races=facts)
    messages = [{"role": "system", "content": (
        "Explain this F1 podium prediction to a fan in a short paragraph. Use only the JSON evidence. "
        "Give the strongest upward and downward features and their approximate sizes in percentage "
        "points (multiply SHAP by 100). Describe what the model relies on, never causation. "
        "Distinguish global importance from this row. Earlier races are historical context only. "
        "If a direction or graph evidence is absent, do not invent it.")},
        {"role": "user", "content": json.dumps(context, allow_nan=False)}]
    try:
        explanation = chat(model_id, messages)["text"]
        error = False
    except providers.ApiError:
        def effect(items):
            return ", ".join(f"{k.replace('_', ' ')} ({100*v:+.1f} percentage points)" for k, v in items) or "none"
        explanation = (f"From a baseline of {result['base_probability']:.1%}, the model estimates "
                       f"a {result['probability']:.1%} podium chance. Strongest upward contributions: "
                       f"{effect(up)}. Strongest downward contributions: {effect(down)}.")
        error = True
    return dict(**result, actual_finish=None if record is None else f"P{int(record.positionOrder)}",
                explanation=explanation, explanation_model=model_id, explanation_error=error,
                graph_facts=facts, graph_context_available=bool(facts))

