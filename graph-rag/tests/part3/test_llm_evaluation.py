"""Evaluation screens cannot silently become semantic quality scores."""
import importlib.util
from collections import Counter
import json
import sys
from pathlib import Path

import pytest
from acl_ms3.config import ROOT
from acl_ms3.llm import providers


def test_comparison_questions_cover_four_per_family_and_boundary_paths():
    cases = json.loads((ROOT / "eval/llm_questions.json").read_text())["cases"]
    assert len({c["id"] for c in cases}) == len(cases)
    ordinary = Counter(c["turns"][0]["expected"]["intent"] for c in cases if c["category"] == "ordinary")
    from acl_ms3.understanding.intents import LABELS
    assert set(ordinary) == set(LABELS) - {"podium_prediction", "out_of_scope"}
    assert min(ordinary.values()) >= 4
    statuses = Counter(t["expected"]["status"] for c in cases for t in c["turns"])
    assert statuses["out_of_scope"] >= 4 and statuses["prediction"] >= 4
    assert statuses["clarify"] and statuses["no_data"]

@pytest.fixture(scope="module")
def evaluator():
    path = ROOT / "scripts/evaluate_llm.py"
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location("llm_evaluation", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def context():
    return {"id":"example/1", "question":"Points in 2022?", "gold":{
        "rows":[{"Driver":"Example Driver", "Points":170.0}], "scope":"Grand Prix only"},
        "grading":{"fields":["Points"], "rows":"first"}}


def test_literal_screen_matches_numeric_format_and_flags_invented_numbers(evaluator):
    assert not evaluator.screen(context(), "Recorded points: 170 in 2022.")["review_flag"]
    flags = evaluator.screen(context(), "Recorded points: 171.")
    assert flags["missing_literals"] == ["Points=170.0"]
    assert flags["new_numeric_literals"] == ["171"]
    # Passing literal coverage does NOT imply a faithful association or answer.
    assert not evaluator.screen(context(), "He did not score 170 points.")["review_flag"]
    assert evaluator.numbers("9th, 1st, 22nd, 3rd, Q1") == {"9", "1", "22", "3"}
    assert evaluator.normalized("2017‑03‑26") == evaluator.normalized("2017-03-26")
    assert not evaluator.screen(context(), "2. Example Driver: 170 points.")["review_flag"]
    assert evaluator.normalized("Lotus &amp; Whitney") == evaluator.normalized("Lotus & Whitney")
    c = context(); c["gold"]["rows"] = [{"Points":2}]
    assert not evaluator.screen(c, "2. Example Driver")["missing_literals"]


def test_unknown_grading_field_is_error_not_free_pass(evaluator):
    c = context(); c["grading"]["fields"] = ["Typo"]
    with pytest.raises(ValueError, match="Unknown grading field"):
        evaluator.screen(c, "Example")


def test_print_items_is_read_only(evaluator, tmp_path, monkeypatch, capsys):
    path = tmp_path / "rating_items.csv"
    path.write_text("answer_id,answer\nexample,Recorded answer\n")
    original = path.read_bytes()
    def forbidden(*args):
        raise AssertionError("Printing must not regenerate evaluation evidence")
    monkeypatch.setattr(evaluator, "export", forbidden)
    monkeypatch.setattr(sys, "argv", ["evaluate_llm.py", "--print-items", "--output", str(tmp_path)])
    evaluator.main()
    assert json.loads(capsys.readouterr().out)["answer_id"] == "example"
    assert path.read_bytes() == original
    assert {p.name for p in tmp_path.iterdir()} == {"rating_items.csv"}
    monkeypatch.setattr(sys, "argv", ["evaluate_llm.py", "--print-items", "--output", str(tmp_path / "missing")])
    with pytest.raises(SystemExit) as error:
        evaluator.main()
    assert error.value.code == 2
    assert not (tmp_path / "missing").exists()


def test_resume_skips_saved_answers_and_preserves_rater_edits(evaluator, tmp_path, monkeypatch):
    c = context(); c.update(status="answer", intent='driver_performance', request_context=None,
                            messages={"zero_shot":[]}, entities={})
    evaluator.dump(tmp_path / "contexts.json", [c])
    evaluator.dump(tmp_path / "manifest.json", {"models":["groq:test"], "max_completion_tokens":12})
    calls = []
    def chat(*args, **kwargs):
        calls.append(True)
        return {"text":"Points: 170.","latency_s":1,"input_tokens":2,"output_tokens":3}
    monkeypatch.setattr(providers, "chat", chat)
    assert evaluator.run(tmp_path, 0)
    rater = tmp_path / "ratings_rater_1.csv"
    rater.write_text("Human edits must survive")
    assert evaluator.run(tmp_path, 0)
    assert calls == [True]
    assert len(evaluator.records(tmp_path)) == 1
    assert rater.read_text() == "Human edits must survive"


def test_rating_export_keeps_query_filters_and_prediction_handoff(evaluator, tmp_path):
    import csv

    c = context()
    c.update(status="answer", intent="driver_performance", request_context=None,
             entities={"circuit_id": {"value": 14, "label": "Monza"}},
             messages={"zero_shot": []})
    c["gold"]["params"] = {"driver_id": 844, "circuit_id": 14, "year_from": 2019}
    prediction = {"id": "prediction/1", "question": "Predict Example Driver from P2",
                  "status": "prediction", "intent": "podium_prediction",
                  "entities": {}, "request_context": None, "system_reply": None,
                  "prediction": {"driver_id": 844, "race_id": None, "grid": 2},
                  "messages": {}}
    evaluator.dump(tmp_path / "contexts.json", [c, prediction])
    evaluator.dump(tmp_path / "manifest.json", {"models": ["groq:test"]})
    (tmp_path / "answers.jsonl").write_text(json.dumps({
        "job_id": "example/1|zero_shot|groq:test", "context_id": "example/1",
        "model": "groq:test", "style": "zero_shot", "text": "170 points."}) + "\n")
    evaluator.export(tmp_path)
    with (tmp_path / "rating_items.csv").open(newline="") as handle:
        answer, handoff = list(csv.DictReader(handle))
    assert json.loads(answer["query_parameters"]) == c["gold"]["params"]
    assert json.loads(answer["entities"])["circuit_id"]["label"] == "Monza"
    assert json.loads(handoff["prediction_payload"]) == prediction["prediction"]
    assert handoff["answer"] == ""  # A routing payload is not a generated prediction.
    # Old frozen runs did not capture this payload; never reconstruct one as observed.
    del prediction["prediction"]
    evaluator.dump(tmp_path / "contexts.json", [c, prediction])
    evaluator.export(tmp_path)
    with (tmp_path / "rating_items.csv").open(newline="") as handle:
        assert list(csv.DictReader(handle))[1]["prediction_payload"] == ""


def test_access_block_saves_progress_and_retries_only_unfinished_jobs(evaluator,tmp_path,monkeypatch):
    c=context();c.update(status='answer',intent='driver_performance',request_context=None,
                       messages={'zero_shot':[]},entities={})
    evaluator.dump(tmp_path/'contexts.json',[c])
    evaluator.dump(tmp_path/'manifest.json',{'models':['groq:test','ollama:test'],'max_completion_tokens':128})
    calls=[]
    def blocked(model,*args,**kwargs):
        calls.append(model)
        if model.startswith('ollama:'):raise providers.ApiError('HTTP 402')
        return {'text':'Points: 170.','latency_s':1,'input_tokens':2,'output_tokens':3}
    monkeypatch.setattr(providers,'chat',blocked)
    assert evaluator.run(tmp_path,0) is False
    assert [a['model'] for a in evaluator.records(tmp_path)]==['groq:test']
    monkeypatch.setattr(providers,'chat',lambda *a,**k:{'text':'Points: 170.'})
    assert evaluator.run(tmp_path,0) is True
    assert [a['model'] for a in evaluator.records(tmp_path)]==['groq:test','ollama:test']


def test_model_selector_preserves_pending_jobs_and_full_run_status(evaluator,tmp_path,monkeypatch):
    c=context();c.update(status='answer',intent='driver_performance',request_context=None,
                        messages={'zero_shot':[]},entities={})
    evaluator.dump(tmp_path/'contexts.json',[c])
    evaluator.dump(tmp_path/'manifest.json',{'models':['groq:test','gemini:test'],'max_completion_tokens':128})
    calls=[]
    def chat(model,*args,**kwargs):
        calls.append(model)
        return {'text':'Points: 170.'}
    monkeypatch.setattr(providers,'chat',chat)
    assert evaluator.run(tmp_path,0,['groq:test']) is False
    assert calls==['groq:test']
    assert json.loads((tmp_path/'summary.json').read_text())['run_complete'] is False
    assert not (tmp_path/'ratings_rater_1.csv').exists()
    with pytest.raises(ValueError,match='frozen manifest'):
        evaluator.run(tmp_path,0,['unknown:model'])
    assert evaluator.run(tmp_path,0,['gemini:test']) is True
    assert calls==['groq:test','gemini:test']
    assert (tmp_path/'ratings_rater_1.csv').exists()


def test_retired_frozen_labels_cannot_trigger_new_api_calls(evaluator,tmp_path,monkeypatch):
    evaluator.dump(tmp_path/'manifest.json',{'models':['groq:test'],'max_completion_tokens':128})
    evaluator.dump(tmp_path/'contexts.json',[{'id':'old/1','intent':'retired_example','messages':{'zero_shot':[]}}])
    def forbidden(*args,**kwargs):raise AssertionError('Retired runs must not spend API quota')
    monkeypatch.setattr(providers,'chat',forbidden)
    with pytest.raises(ValueError,match='retired intents'):
        evaluator.run(tmp_path,0)


@pytest.mark.parametrize('code', ['HTTP 429', 'HTTP 402', 'HTTP 401'])
def test_blocked_provider_does_not_block_later_models_or_consume_pending_jobs(evaluator,tmp_path,monkeypatch,code):
    c=context();c.update(status='answer',intent='driver_performance',request_context=None,
                        messages={'zero_shot': [], 'few_shot': []},entities={})
    evaluator.dump(tmp_path/'contexts.json',[c])
    evaluator.dump(tmp_path/'manifest.json',{'models':['groq:test','gemini:test'],'max_completion_tokens':128})
    calls=[]
    def chat(model,*args,**kwargs):
        calls.append(model)
        if model.startswith('groq:'):
            raise providers.ApiError(code,retry_after_s=120)
        return {'text':'Points: 170.','credential_slot':'GEMINI_API_KEY'}
    monkeypatch.setattr(providers,'chat',chat)
    monkeypatch.setattr(evaluator.time,'sleep',lambda seconds:None)
    assert evaluator.run(tmp_path,0) is False
    assert calls == ['groq:test','gemini:test','gemini:test']
    assert len(evaluator.records(tmp_path)) == 2
    assert all(r['model']=='gemini:test' for r in evaluator.records(tmp_path))
    events=[json.loads(line) for line in (tmp_path/'execution_events.jsonl').read_text().splitlines()]
    assert any(e['event']=='provider_paused' and e['model']=='groq:test' for e in events)
    monkeypatch.setattr(providers,'chat',lambda *a,**k:{'text':'Points: 170.'})
    assert evaluator.run(tmp_path,0) is True
    assert len(evaluator.records(tmp_path)) == 4


def test_concurrent_evaluation_is_rejected_before_api_calls(evaluator,tmp_path,monkeypatch):
    import fcntl
    with (tmp_path/'.evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def forbidden(*args,**kwargs):raise AssertionError('Duplicate evaluation attempted')
        monkeypatch.setattr(providers,'chat',forbidden)
        with pytest.raises(RuntimeError,match='already has a running'):
            evaluator.run(tmp_path,0)



def test_mixed_rate_limit_and_rejected_backup_are_shown_separately(evaluator,tmp_path,monkeypatch,capsys):
    c=context();c.update(status='answer',intent='driver_performance',request_context=None,
                        messages={'zero_shot':[]},entities={})
    evaluator.dump(tmp_path/'contexts.json',[c])
    evaluator.dump(tmp_path/'manifest.json',{'models':['openrouter:test'],'max_completion_tokens':128})
    def unavailable(*args,**kwargs):
        error=providers.ApiError('HTTP 429',retry_after_s=60)
        error.credentials_exhausted=True
        error.credential_attempts=[{'credential_slot':'OPENROUTER_API_KEY','result':'HTTP 429'},
                                   {'credential_slot':'OPENROUTER_API_KEY_2','result':'HTTP 401'}]
        raise error
    monkeypatch.setattr(providers,'chat',unavailable)
    assert evaluator.run(tmp_path,0) is False
    output=capsys.readouterr().out
    assert 'OPENROUTER_API_KEY: HTTP 429' in output
    assert 'OPENROUTER_API_KEY_2: HTTP 401' in output
    assert not evaluator.records(tmp_path)
