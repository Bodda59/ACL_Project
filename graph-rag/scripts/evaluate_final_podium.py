"""Replay the final file's five podium cases and attach their archived zero-shot explanations."""
import argparse
import json
from pathlib import Path

import numpy as np

from acl_ms3.config import RESULTS
from acl_ms3.podium import PodiumModel, artifact_path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(directory):
    spec = read(directory / "qa_final_questions.json")["podium_explanation_cases"]
    source = RESULTS / "qualitative_2026_12_08"
    models = read(source / "manifest.json")["models"]
    contexts = {c["case"]: c for c in read(source / "contexts.json")}
    saved = {}
    for model_id in models:
        for line in (source / (model_id.partition(":")[0] + ".jsonl")).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("text"):
                saved[row["num"], row["model"]] = row["text"]

    model = PodiumModel(artifact_path())
    if len(spec["cases"]) < 5 or {c["expected"]["predicted_podium"] for c in spec["cases"]} != {True, False}:
        raise ValueError("Expected at least five explanation cases covering both predicted classes.")
    results = []
    for c in spec["cases"]:
        expected = c["expected"]
        archived = contexts[c["id"]]
        evidence = archived["gold"]
        if (archived["question"] != c["question"] or archived["messages"][0]["content"] != spec["explanation_instruction"]
                or evidence["global_mean_absolute_SHAP"] != spec["global_mean_absolute_shap"]
                or any(evidence[k] != v for k, v in expected.items())):
            raise ValueError(f"Archived explanation evidence differs for {c['id']}")
        year, race = c["race"].split(" ", 1)
        record = model.find_record(c["driver"], race, int(year))
        if record is None:
            raise ValueError(f"No matching driver/race record for {c['id']}")
        np.testing.assert_allclose(record[model.features].astype(float), [expected["features"][k] for k in model.features])
        score = model.score(expected["features"])
        checks = {k: bool(np.isclose(score[k], expected[k], rtol=1e-5, atol=1e-6))
                  for k in ("probability", "threshold")}
        checks["class"] = score["predicted_podium"] == expected["predicted_podium"]
        checks["baseline"] = bool(np.isclose(score["base_probability"], expected["baseline"], atol=1e-6))
        for direction, positive in (("strongest_positive", True), ("strongest_negative", False)):
            ranked = [(k,v) for k,v in score["contributions"] if (v > 0 if positive else v < 0)][:3]
            ref = expected[direction]
            checks[direction] = ([k for k,v in ranked] == [k for k,v in ref] and
                                 bool(np.allclose([v for k,v in ranked], [v for k,v in ref], atol=1e-5)))
        results.append(dict(id=c["id"], question=c["question"], driver=c["driver"], race=c["race"],
                            checks=checks, passed=all(checks.values()), actual_finish=int(record.positionOrder),
                            **score, saved_explanations={m:saved[archived["num"],m] for m in models}))
    (directory / "podium_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(sum(c["passed"] for c in results), "/", len(results), "podium cases matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    evaluate(parser.parse_args().directory)
