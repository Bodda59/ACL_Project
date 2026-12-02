"""Replay five held-out driver/race cases against the exported notebook probabilities."""
import argparse
import json

import numpy as np

from acl_ms3.llm.providers import available_models
from acl_ms3.podium import PodiumModel, artifact_path, explain_prediction
from acl_ms3.retrieval.neo4j_client import GraphClient


def select_cases(model):
    rows = model.records.dropna(subset=["ms1_probability", *model.features])
    threshold = model.meta["threshold"]
    groups = [rows[rows.ms1_probability >= threshold], rows[rows.ms1_probability < threshold]]
    cases = []
    for group, count in zip(groups, [2, 3]):
        selected = group.drop_duplicates("raceId").sample(count, random_state=42)
        cases.extend(row for _, row in selected.iterrows())
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=next(iter(available_models()), "groq:openai/gpt-oss-120b"))
    parser.add_argument("--offline", action="store_true", help="Skip graph and language-model calls.")
    args = parser.parse_args()
    model = PodiumModel(artifact_path())
    graph = None if args.offline else GraphClient()
    kwargs = {}
    if args.offline:
        from acl_ms3.llm.providers import ApiError

        def offline(*args):
            raise ApiError("offline")
        kwargs["chat"] = offline
    try:
        for row in select_cases(model):
            values = row[model.features].astype(float).to_dict()
            result = explain_prediction(model, values, row.driver, row.race, args.model, graph, **kwargs)
            np.testing.assert_allclose(result["probability"], row.ms1_probability, rtol=1e-5, atol=1e-6)
            assert result["predicted_podium"] == (row.ms1_probability >= model.meta["threshold"])
            print(json.dumps(dict(driver=row.driver, race=row.race, year=int(row.year),
                                  notebook_probability=row.ms1_probability, features=values, **result)))
    finally:
        if graph is not None:
            graph.close()


if __name__ == "__main__":
    main()

