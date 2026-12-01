"""Call every model in LLM_MODELS once with a real grounded prompt. Never prints keys.

    uv run python scripts/check_models.py
"""
import argparse
import sys

from acl_ms3.llm import prompts, providers
from acl_ms3.retrieval.templates import TEMPLATES

HINTS = {
    "missing key": "add the key to .env in this project folder",
    "HTTP 401": "the key was rejected",
    "HTTP 403": "access refused for this key or network",
    "HTTP 402": "provider credit/quota requirement; no paid fallback is selected automatically",
    "HTTP 404": "this model id is not available to your account",
    "HTTP 429": "rate limit reached; respect retry-after or check the provider quota reset",
}
# A fixed, real result (2019 German GP podium) so every model gets the same input.
ROWS = [{"Finishing_Order": 1, "Driver": "Max Verstappen", "Constructor": "Red Bull", "Grid": 2},
        {"Finishing_Order": 2, "Driver": "Sebastian Vettel", "Constructor": "Ferrari", "Grid": 20},
        {"Finishing_Order": 3, "Driver": "Daniil Kvyat", "Constructor": "Toro Rosso", "Grid": 14}]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    argparse.ArgumentParser(description=__doc__).parse_args()
    models = providers.available_models()
    if not models:
        print("LLM_MODELS is empty. See .env.example.")
        return 1
    for model in models:
        provider = model.partition(":")[0]
        if provider not in providers.PROVIDERS:
            print(f"Unsupported provider: {provider}")
            return 1
        key_variable = providers.PROVIDERS[provider][1]
        if not providers.credential_slots(provider):
            print(f"{key_variable} is empty: add it to .env and save.")
            return 1
    messages = prompts.build("Who was on the podium at the 2019 German Grand Prix?", "race_circuit_facts",
                             {"race_id": {"label": "2019 German Grand Prix"}}, ROWS,
                             TEMPLATES["T_race_classification"].scope)
    failed = 0
    for model in models:
        try:
            answer = providers.chat(model, messages)
        except providers.ApiError as error:
            failed += 1
            print(f"\nFAILED {model}: {error}  {HINTS.get(str(error), '')}")
            continue
        print(f"\nOK {model}  {answer['latency_s']} s, {answer['input_tokens']} tokens in, "
              f"{answer['output_tokens']} out\n{answer['text']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
