"""Compare direct zero-shot replies on the frozen output of the final QA run."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
from pathlib import Path

from acl_ms3.llm import prompts, providers


def collect(directory, models):
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(report_path.read_bytes()).hexdigest()
    jobs = {}
    for case in report["cases"]:
        history = []
        for turn in case["turns"]:
            actual = turn["actual"]
            gold = turn["gold"] or {}
            key = f"{case['id']}/{turn['turn']}"
            jobs[key] = prompts.build(turn["question"], actual["intent"], {}, actual["rows"] or [],
                                      gold.get("scope", "No graph rows were retrieved for this turn."),
                                      request_context=" ".join(history), parameters=actual["params"])
            history.append(turn["question"])
            if actual["reply"]:
                history.append(actual["reply"])

    def run(model):
        path = directory / (model.partition(":")[0] + "_answers.jsonl")
        done = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row["source_sha256"] != digest or row["model"] != model or row["messages"] != jobs[row["turn"]]:
                    raise ValueError("Saved answers use a different model or evaluation input.")
                done.add(row["turn"])
        remaining = iter(key for key in jobs if key not in done)
        workers = 3 if model.startswith("openrouter:") else 1
        with ThreadPoolExecutor(max_workers=workers) as requests:
            pending = {}
            stopped = False
            while True:
                while len(pending) < workers and not stopped:
                    key = next(remaining, None)
                    if key is None:
                        break
                    future = requests.submit(providers.chat, model, jobs[key], max_completion_tokens=8192)
                    pending[future] = key
                if not pending:
                    break
                complete, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in complete:
                    key = pending.pop(future)
                    try:
                        response = future.result()
                    except providers.ApiError as error:
                        print(model, key, str(error), flush=True)
                        if str(error) in {"HTTP 401", "HTTP 402", "HTTP 403", "HTTP 429", "missing key"}:
                            stopped = True
                        continue
                    record = dict(turn=key, model=model, source_sha256=digest, messages=jobs[key], text=response["text"])
                    with path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    done.add(key)
        print(model, len(done), "/", len(jobs), flush=True)
        return len(jobs) - len(done)
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        return sum(pool.map(run, models))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    if collect(args.directory, args.models):
        raise SystemExit("Some replies are pending. Repeat the command to resume.")
