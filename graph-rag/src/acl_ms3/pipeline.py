"""message + session -> intent, entities, template, rows, answers, log record.

The contract for callers is docs/handoff.md (Integration API).
"""
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from acl_ms3 import turnlog
from acl_ms3.llm import fallback, prompts, providers
from acl_ms3.retrieval import router, subgraph
from acl_ms3.retrieval.templates import TEMPLATES
from acl_ms3.understanding import entities, rules
from acl_ms3.understanding.entities import find_races, narrow
from acl_ms3.understanding.gazetteer import Gazetteer, normalise
from acl_ms3.understanding.intents import OUT_OF_SCOPE_CUES, Decision, is_elliptical, metadata_request
from acl_ms3.understanding.session import Session, merge
from acl_ms3.understanding.issues import ALL_STATUSES, status_filter

OUT_OF_SCOPE_REPLY = "I don't have the knowledge to answer that question."
NO_DATA_REPLY = "The knowledge graph has no data for that question."
REPHRASE_REPLY = "I'm not sure what you're asking. Could you rephrase your question?"
STALE_REPLY = ("I couldn't answer your last question, so I don't know what to apply this to. "
               "Please ask the full question.")
API_ERROR = "API connection error"

RACE_INTENTS = ("race_circuit_facts", "qualifying_grid", "pit_stops", "podium_prediction", "recorded_issues")
TEAM_INTENTS = ("constructor_performance",)
ASK = {
    "driver_id": "Which driver do you mean?",
    "driver2_id": "Who should I compare them with?",
    "constructor_id": "Which team do you mean?",
    "constructor2_id": "Which second team?",
    "circuit_id": "Which circuit do you mean?",
    "country": "Which country?",
    "nationality": "Which nationality?",
    "year": "Which season?",
    "year_from": "Which two seasons should I compare?",
    "year_to": "Which two seasons should I compare?",
    "gp_name": "Which Grand Prix or circuit?",
    "metric": "Ranked by what: wins, podiums, poles, points, starts or fastest laps?",
}
# Never filled from the cache for a new question: the user has to name them.
NOT_FROM_CACHE = ("driver2_id", "constructor2_id", "metric", "country", "nationality",
                  "driver_id", "constructor_id", "year_from", "year_to", "before_date")
# slot named in a message -> template parameters that can honour it
HONOURED_BY = {
    "driver_id": ("driver_id",), "driver2_id": ("driver2_id",),
    "constructor_id": ("constructor_id",), "constructor2_id": ("constructor2_id",),
    "circuit_id": ("circuit_id", "race_id"), "gp_name": ("race_id",),
    "year": ("year", "year_from", "race_id", "birth_year"),
    "year_from": ("year_from",), "year_to": ("year_to",),
    "nationality": ("nationality",), "country": ("country",), "round": ("round",),
}


@dataclass
class PipelineResult:
    message: str
    status: str = "clarify"
    reply: str | None = None
    intent: str | None = None
    intent_info: dict = field(default_factory=dict)
    entities: dict = field(default_factory=dict)
    cache: dict = field(default_factory=dict)
    clarification: dict | None = None
    template_id: str | None = None
    cypher: str | None = None
    params: dict | None = None
    rows: list = field(default_factory=list)
    scope_note: str | None = None
    graph: dict | None = None
    answers: list = field(default_factory=list)
    prediction: dict | None = None
    log: dict = field(default_factory=dict)
    prompt_style: str = "zero_shot"
    request_context: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class Clarify(Exception):
    def __init__(self, question, slot=None, options=(), phrase=None):
        super().__init__(question)
        self.question, self.slot, self.options, self.phrase = question, slot, list(options), phrase


class Pipeline:
    def __init__(self, graph=None, gazetteer=None, classifier=None, chat=providers.chat,
                 write_log=turnlog.write):
        """classifier: function(extraction, cached_intent) -> Decision."""
        if graph is None:
            from acl_ms3.retrieval.neo4j_client import GraphClient

            graph = GraphClient()
        self.graph = graph
        self.gaz = gazetteer or Gazetteer.load()
        if classifier is None:
            if os.getenv("INTENT_CLASSIFIER", "rules") == "embedding":
                from acl_ms3.understanding.embeddings import EmbeddingClassifier

                classifier = EmbeddingClassifier().classify
            else:
                classifier = rules.classify
        self.classifier = classifier
        self.chat = chat
        self.write_log = write_log

    available_models = staticmethod(providers.available_models)

    # ------------------------------------------------------------------ public

    def handle(self, message: str, session: Session, models: list[str] | None = None, *,
               prompt_style: str = "zero_shot") -> PipelineResult:
        if prompt_style not in prompts.STYLES:
            raise ValueError(f"Unknown prompt style: {prompt_style}")
        result = PipelineResult(message=message, prompt_style=prompt_style)
        try:
            self._turn(message, session, models, result)
        except Clarify as ask:
            result.status = "clarify"
            result.reply = ask.question
            result.clarification = {"question": ask.question, "slot": ask.slot,
                                    "options": ask.options}
        result.cache = session.snapshot(self._label)
        result.log = self._record(session, result)
        self.write_log(result.log)
        return result

    # ------------------------------------------------------------------ one turn

    def _turn(self, message, session, models, result):
        pending, session.pending = session.pending, None
        resolved, carried, forced, typed = {}, {}, None, False
        if pending:
            choice = self._match_option(message, pending["options"])
            if choice is not None:
                resolved = dict(pending["resolved"])
                if pending["phrase"]:
                    resolved[pending["phrase"]] = choice["value"]
                    if pending["slot"] in ("driver_id", "driver2_id"):
                        session.surname_choices[pending["phrase"]] = choice["value"]
                else:
                    carried = {pending["slot"]: choice["value"]}
                carried = {**pending["carried"], **carried}
                message, forced = pending["message"], pending["intent"]

        extraction = entities.extract(message, self.gaz)
        if extraction.errors:
            session.pending = pending
            if not pending:
                session.stale = True
            result.status, result.reply = "clarify", " ".join(extraction.errors)
            result.clarification = {"question": result.reply, "slot": None, "options": []}
            return
        metric_reply = pending and pending["slot"] == "metric" and router.metric_in(extraction.masked)
        if (pending and forced is None and (extraction.has_entity or metric_reply)
                and not rules.match(extraction.masked)
                and not OUT_OF_SCOPE_CUES.search(extraction.masked)
                and not metadata_request(extraction)):
            # A typed answer ("2019", "German Grand Prix"): keep the question, add the value.
            if not self._answers_pending_slot(pending["slot"], extraction):
                # An unrelated entity is not an answer to "Which season?".
                # Keep the unfinished question without adding an unintended filter.
                session.pending = pending
                result.intent = pending["intent"]
                result.intent_info = Decision(pending["intent"], "follow_up", "rules",
                                              "reply does not provide the requested detail").to_dict()
                raise Clarify(pending.get("question") or ASK.get(pending["slot"], REPHRASE_REPLY),
                              pending["slot"], pending["options"])
            forced, carried, resolved = pending["intent"], dict(pending["slots"]), dict(pending["resolved"])
            typed = True
            # keep the original question's wording so the router still sees what was asked
            extraction.masked = f"{pending['masked']} {extraction.masked}"

        decision = (Decision(forced, "follow_up", "rules", "answer to a clarification")
                    if forced else self.classifier(extraction, session.intent))
        result.intent, result.intent_info = decision.intent, decision.to_dict()

        if decision.intent == "out_of_scope":   # the cache is left untouched
            session.pending = pending
            result.status, result.reply = "out_of_scope", OUT_OF_SCOPE_REPLY
            return
        if decision.intent is None:
            session.stale = True
            result.status, result.reply = "clarify", REPHRASE_REPLY
            result.clarification = {"question": REPHRASE_REPLY, "slot": None, "options": []}
            return

        if session.stale and decision.status == "follow_up" and not forced:
            raise Clarify(STALE_REPLY)

        intent = decision.intent
        # A clicked choice re-runs the original message, so it stays a follow-up if it was one.
        # A typed answer already carries the earlier slots.
        elliptical = not typed and is_elliptical(extraction.masked)
        # Keep a typed answer in the replayable question. If it is ambiguous,
        # selecting a candidate must not lose the newly supplied name.
        state = {"message": f"{pending['message']} {message}" if typed else message, "intent": intent,
                 "resolved": resolved, "carried": carried, "masked": extraction.masked}
        result.request_context = state["message"]
        try:
            slots, sources = self._slots(intent, extraction, session, elliptical, resolved, carried,
                                         reply_slot=pending["slot"] if typed else None)
            self._run(intent, extraction, session, slots, sources, elliptical, result, models)
        except Clarify as ask:
            session.pending = {**state, "slot": ask.slot, "options": ask.options,
                               "question": ask.question,
                               "phrase": ask.phrase,
                               "slots": getattr(ask, "slots", carried)}
            raise

    @staticmethod
    def _answers_pending_slot(slot, extraction):
        if slot == "year":
            return extraction.year is not None
        if slot in ("year_from", "year_to"):
            return extraction.year_from is not None and extraction.year_to is not None
        if slot == "metric":
            return router.metric_in(extraction.masked) is not None
        kind = {"driver_id": "driver", "driver2_id": "driver",
                "constructor_id": "constructor", "constructor2_id": "constructor",
                "circuit_id": "circuit", "gp_name": "gp", "nationality": "nationality",
                "country": "country"}.get(slot)
        if kind:
            return bool(extraction.of(kind) or (
                kind in ("driver", "constructor") and extraction.of("driver_or_team")))
        return True  # a choice between question types or race candidates

    # ------------------------------------------------------------------ entities

    def _slots(self, intent, ex, session, elliptical, resolved, carried, *, reply_slot=None):
        base = dict(session.context) if elliptical else {}
        named, sources = {}, {}

        for slot in ("year", "year_from", "year_to"):
            if getattr(ex, slot) is not None:
                named[slot] = getattr(ex, slot)
        for kind, slot in (("gp", "gp_name"), ("nationality", "nationality"), ("country", "country")):
            if ex.of(kind):
                named[slot] = ex.of(kind)[0].candidates[0]
        if ex.round is not None:
            named["round"] = ex.round
        metric = router.metric_in(ex.masked)
        if (intent in ("driver_performance", "constructor_performance") and metric
                and (rules.question_kind(ex.masked) or (None,))[0] == "records_rankings"):
            named["metric"] = metric

        timed = merge(merge(base, carried), named)
        years = None
        if timed.get("year"):
            years = [timed["year"]]
        elif timed.get("year_from"):
            years = range(timed["year_from"], timed["year_to"] + 1)

        for mention in ex.of("circuit")[:1]:
            named["circuit_id"] = self._pick("circuit_id", "circuit", mention, session, resolved,
                                             ask=intent != "podium_prediction", years=years)

        race_ids = None
        timed = merge(merge(base, carried), named)
        if intent in RACE_INTENTS and timed.get("year") and (timed.get("gp_name") or timed.get("circuit_id")):
            race_ids = find_races(self.gaz, timed["year"], timed.get("gp_name"), timed.get("circuit_id")) or None

        found = {"driver": [], "constructor": []}
        for mention in ex.mentions:
            if mention.kind not in ("driver", "constructor", "driver_or_team"):
                continue
            kind, candidates = mention.kind, mention.candidates
            if kind == "driver_or_team":
                if intent in TEAM_INTENTS:
                    kind, candidates = "constructor", [v for k, v in candidates if k == "constructor"]
                else:
                    kind, candidates = "driver", [v for k, v in candidates if k == "driver"]
            slot = kind + ("_id" if not found[kind] else "2_id")
            if not found[kind] and reply_slot in (f"{kind}_id", f"{kind}2_id"):
                slot = reply_slot
            value = self._pick(slot, kind, type(mention)(kind, mention.text, candidates), session,
                               resolved, ask=intent != "podium_prediction",
                               years=years, race_ids=race_ids)
            if value is not None and value not in found[kind]:
                found[kind].append(value)

        for kind, values in found.items():
            if len(values) > 2:
                self._missing("I can compare at most two drivers or two constructors. "
                              "Please ask about one pair.", None, {})
            first, second = f"{kind}_id", f"{kind}2_id"
            if reply_slot == second and len(values) == 1:
                named[second] = values[0]          # answer to "Who should I compare them with?"
            elif ex.pronoun == "person" and kind == "driver" and values and intent == "head_to_head":
                named[second] = values[0]          # "compare him with Bottas"
            elif elliptical and len(values) == 1 and base.get(second):
                named[second] = values[0]          # in a comparison, replace the second one
            else:
                for slot, value in zip((first, second), values):
                    named[slot] = value

        slots = merge(merge(base, carried), named)
        for slot in slots:
            sources[slot] = "message" if slot in named else "choice" if slot in carried else "cache"
        for mention in ex.mentions:
            if mention.text in resolved or mention.text in session.surname_choices:
                chosen = resolved.get(mention.text, session.surname_choices.get(mention.text))
                for slot, value in named.items():
                    if value == chosen:
                        sources[slot] = "choice"

        def from_cache(slot):
            if slot not in slots and slot in session.last:
                slots[slot], sources[slot] = session.last[slot], "cache"

        # Pronouns are the one thing resolved before routing: they decide which template fits.
        if ex.pronoun == "person" and "driver_id" not in slots:
            from_cache("driver_id")
            if "driver_id" not in slots:
                self._missing("Who do you mean? Please name the driver.", "driver_id", slots)
        if ex.pronoun == "plural" and not found["driver"] and not found["constructor"]:
            before = len(slots)
            from_cache("constructor_id")
            if len(slots) == before:
                from_cache("driver_id")
            if not {"driver_id", "constructor_id"} & slots.keys():
                self._missing("Who do you mean? Please name the driver or team.", "driver_id", slots)

        return slots, sources

    @staticmethod
    def _fill_required(intent, template, session, slots, sources):
        """Fill only what the chosen template needs and the message did not give."""
        def from_cache(slot):
            if slot not in slots and slot in session.last:
                slots[slot], sources[slot] = session.last[slot], "cache"

        for need in template.required:
            if need == "race_id":
                if not {"gp_name", "circuit_id"} & slots.keys():
                    from_cache("gp_name")
                    if "gp_name" not in slots:
                        from_cache("circuit_id")
                from_cache("year")
            elif need == "driver_id" and intent == "head_to_head":
                continue          # a comparison names its drivers (or uses a pronoun)
            elif need == "year" and "year_from" in slots:
                continue
            elif need not in NOT_FROM_CACHE:
                from_cache(need)

    def _pick(self, slot, kind, mention, session, resolved, *, ask, years=None, race_ids=None):
        candidates = narrow(kind, mention.candidates, self.gaz, race_ids=race_ids, years=years)
        if len(candidates) == 1:
            return candidates[0]
        for chosen in (resolved.get(mention.text), session.surname_choices.get(mention.text)):
            if chosen in candidates:
                return chosen
        if not ask:
            return None
        options = []
        for value in candidates[:12]:
            label = self.gaz.label(kind, value)
            detail = (self.gaz.drivers[value]["nationality"] if kind == "driver"
                      else self.gaz.circuits[value]["location"] if kind == "circuit"
                      else self.gaz.constructors[value]["nationality"])
            options.append({"label": f"{label} ({detail})", "reply": label, "value": value})
        raise Clarify(f"Which {mention.text.title()} do you mean?", slot, options, mention.text)

    def _missing(self, question, slot, slots):
        ask = Clarify(question, slot)
        ask.slots = dict(slots)
        raise ask

    # ------------------------------------------------------------------ retrieval and answer

    def _run(self, intent, ex, session, slots, sources, elliptical, result, models):
        if intent == "podium_prediction":
            race_id = None
            if slots.get("year") and (slots.get("gp_name") or slots.get("circuit_id")):
                ids = find_races(self.gaz, slots["year"], slots.get("gp_name"), slots.get("circuit_id"))
                race_id = ids[0] if len(ids) == 1 else None
            grid = ex.grid if ex.grid is not None else None
            result.status = "prediction"
            result.prediction = {"driver_id": slots.get("driver_id"), "race_id": race_id, "grid": grid}
            result.entities = self._entities(slots, sources)
            session.remember(intent, slots)
            return

        if intent == "race_circuit_facts" and not {"gp_name", "circuit_id"} & slots.keys() \
                and re.search(r"\bwho won\b", ex.masked):
            year = slots.get("year", "")
            self._missing_choice(
                f"Do you mean one Grand Prix in {year} (tell me which), every race that season, "
                f"or who scored the most points?",
                [{"label": f"Winner of every race in {year}", "value": None,
                  "reply": f"List the winners in the {year} season calendar"},
                 {"label": f"Points leader of {year}", "value": None,
                  "reply": f"Who scored the most points in {year}?"}] if year else [], slots)

        if (intent == "head_to_head" and "constructor_id" in slots
                and "constructor2_id" not in slots and "driver_id" not in slots):
            self._missing(ASK["constructor2_id"], "constructor2_id", slots)

        if intent == "recorded_issues" and len(set(re.findall(r"\b\d{4}\b", result.message))) > 2:
            result.status, result.reply = "unsupported", "Please compare individual seasons within one year range; two separate periods are not supported yet."
            session.stale = True
            return
        template, why, specific = router.route(intent, ex.masked, slots)
        cue = ex.masked
        if elliptical and session.intent == intent and session.template_id:
            previous = TEMPLATES[session.template_id]
            takes = set(previous.required) | set(previous.optional)
            fits = all(takes & set(HONOURED_BY[s]) for s, source in sources.items()
                       if source != "cache" and s in HONOURED_BY)
            if not specific and fits:
                template, why = previous, ""
            cue = f"{session.cue} {ex.masked}"     # keep "slowest", "teams", "podium"...
            result.request_context = cue
        if template is None:
            session.stale = True
            result.status, result.reply = "unsupported", why
            return

        previous_options = (session.query_options if elliptical and session.intent == intent
                            and session.template_id == template.id else {})

        self._fill_required(intent, template, session, slots, sources)
        for need in template.required:
            if need == "race_id":
                if not {"gp_name", "circuit_id"} & slots.keys():
                    self._missing(ASK["gp_name"], "gp_name", slots)
                if "year" not in slots:
                    self._missing(ASK["year"], "year", slots)
            elif need not in slots:
                self._missing(ASK[need], need, slots)
        if template.id == "T_driver_search" and not {"nationality", "year"} & slots.keys():
            self._missing(ASK["nationality"], "nationality", slots)
        for first, second in (("driver_id", "driver2_id"), ("constructor_id", "constructor2_id")):
            if second in template.required and slots.get(first) == slots.get(second):
                self._missing(ASK[second], second, {k: v for k, v in slots.items() if k != second})

        accepted = set(template.required) | set(template.optional)
        ignored = [s for s, source in sources.items()
                   if source != "cache" and s in HONOURED_BY and not accepted & set(HONOURED_BY[s])]
        if ignored:
            session.stale = True
            names = ", ".join(sorted({s.replace("_id", "").replace("_", " ") for s in ignored}))
            result.status = "unsupported"
            result.reply = f"I can't filter this kind of question by {names} yet."
            return

        values = {k: v for k, v in slots.items() if k in accepted}
        if "year" in slots and "year_from" in accepted:
            values["year_from"] = values["year_to"] = slots["year"]
        if "birth_year" in accepted and "year" in slots:
            values["birth_year"] = slots["year"]
        if "kind" in template.defaults:
            if re.search(router.TEAM_WORDS, ex.masked):
                values["kind"] = "team"
            elif re.search(r"\bdrivers?\b", ex.masked):
                values["kind"] = "driver"
            else:
                values["kind"] = previous_options.get("kind", template.defaults["kind"])
        if ("race_id" in template.required or slots.get("race_id") is not None
                or ("race_id" in accepted and slots.get("gp_name"))):
            if "year" not in slots and slots.get("race_id") is None:
                self._missing(ASK["year"], "year", slots)
            values["race_id"] = slots.get("race_id") or self._race(slots, result, session, intent, sources)
            if values["race_id"] is None:
                return
        if ex.top_n:
            values["limit"] = ex.top_n
        elif template.id == "T_race_classification" and re.search(r"\bwon\b|\bwinn\w+|\bpodium\b", ex.masked):
            values["limit"] = 3
        elif "limit" in accepted and "limit" in previous_options:
            values["limit"] = previous_options["limit"]
        if "slowest" in accepted:
            if re.search(r"\bslowest\b|\blongest\b", ex.masked):
                values["slowest"] = True
            elif re.search(r"\bfastest\b|\bquickest\b|\bshortest\b", ex.masked):
                values["slowest"] = False
            else:
                values["slowest"] = previous_options.get("slowest", False)

        if intent == "recorded_issues":
            chosen = status_filter(ex.masked)
            retirement = bool(re.search(r"\bretir\w*|\bdnfs?\b|\bdid not finish\b|\bnon finishers?\b", ex.masked))
            values["issue_outcome"] = ("R" if retirement else previous_options.get("issue_outcome"))
            values["issue_statuses"] = (chosen or previous_options.get("issue_statuses")
                                      or (ALL_STATUSES if retirement else template.defaults["issue_statuses"]))
            if re.search(r"\bnot (?:mechanical|engine|gearbox|accident|collision)\b", ex.masked):
                result.status, result.reply = "unsupported", "Please use a positive recorded-issue filter; issue exclusions are not supported."
                session.stale = True
                return

        params = template.params(values)
        used = {s: v for s, v in slots.items() if accepted & set(HONOURED_BY.get(s, (s,)))}
        if params.get("race_id") is not None:
            used["race_id"], sources["race_id"] = params["race_id"], "derived"
        result.entities = self._entities(used, sources)
        result.template_id, result.cypher, result.params = template.id, template.cypher.strip(), params
        result.scope_note = template.scope
        session.remember(intent, {s: v for s, v in slots.items() if s != "race_id"},
                         template.id, cue,
                         query_options={k: params[k] for k in ("limit", "slowest", "kind", "issue_statuses", "issue_outcome")
                                        if k in params})

        try:
            result.rows = self.graph.run(template.cypher, params)
            if result.rows and template.graph_cypher:
                result.graph = subgraph.build(self.graph.run_records(template.graph_cypher, params))
        except Exception:
            session.stale = True
            result.status, result.reply = "error", "The knowledge graph could not be queried."
            return
        if not result.rows:
            result.status, result.reply = "no_data", NO_DATA_REPLY
            return

        result.status = "answer"
        messages = prompts.build(result.message, intent, result.entities, result.rows, template.scope,
                                 style=result.prompt_style, request_context=result.request_context,
                                 parameters=params)
        wanted = models or providers.available_models()[:1] or [None]
        result.answers = [self._answer(model, messages, result) for model in wanted]

    def _missing_choice(self, question, options, slots):
        ask = Clarify(question, None, options)
        ask.slots = dict(slots)
        raise ask

    def _race(self, slots, result, session, intent, sources):
        ids = find_races(self.gaz, slots["year"], slots.get("gp_name"), slots.get("circuit_id"))
        if len(ids) == 1:
            return ids[0]
        if not ids:
            result.status, result.reply = "no_data", NO_DATA_REPLY
            result.entities = self._entities(slots, sources)
            session.remember(intent, slots)
            return None
        options = [{"label": self.gaz.label("race", i), "reply": self.gaz.label("race", i), "value": i}
                   for i in ids]
        ask = Clarify("There was more than one race there that season. Which one?", "race_id", options)
        ask.slots = dict(slots)
        raise ask

    def _answer(self, model, messages, result):
        answer = {"model": model, "text": None, "error": None, "used_fallback": False,
                  "latency_s": None, "input_tokens": None, "output_tokens": None,
                  "prompt": prompts.as_text(messages)}
        try:
            if model is None:
                raise providers.ApiError("no model configured")
            generated = self.chat(model, messages)
            answer.update(generated)  # Preserve billed usage even if validation rejects the text.
            # Reject the demonstrated date-copying failure; this is not a full
            # faithfulness check (natural-language dates/associations need review).
            date_pattern = r"\b\d{4}-\d{2}-\d{2}\b"
            supplied_dates = set(re.findall(date_pattern, messages[-1]["content"]))
            if set(re.findall(date_pattern, generated["text"])) - supplied_dates:
                raise providers.ApiError("unsupported date in generated answer")
        except providers.ApiError as error:
            # Non-final responses can still report billed usage. Retain it in
            # the turn log while keeping fallback text out of model-quality means.
            for source, target in (("prompt_tokens", "input_tokens"),
                                   ("completion_tokens", "output_tokens")):
                if error.usage.get(source) is not None:
                    answer[target] = error.usage[source]
            answer.update(error=API_ERROR, used_fallback=True,
                          text=fallback.describe(result.rows, result.scope_note))
        return answer

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _match_option(message, options):
        wanted = normalise(message)
        for option in options:
            if option["value"] is not None and wanted in (normalise(option["reply"]),
                                                          normalise(option["label"])):
                return option
        words = set(wanted.split())
        partial = [o for o in options if o["value"] is not None
                   and words and words <= set(normalise(o["reply"]).split())]
        return partial[0] if len(partial) == 1 else None

    def _label(self, slot, value) -> str:
        kind = {"driver_id": "driver", "driver2_id": "driver", "constructor_id": "constructor",
                "constructor2_id": "constructor", "circuit_id": "circuit", "race_id": "race"}.get(slot)
        return self.gaz.label(kind, value) if kind else str(value)

    def _entities(self, slots, sources):
        return {s: {"value": v, "label": self._label(s, v), "source": sources.get(s, "message")}
                for s, v in slots.items()}

    def _record(self, session, result) -> dict:
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "session_id": session.session_id, "message": result.message,
            "prompt_style": result.prompt_style, "request_context": result.request_context,
            "status": result.status, "intent": result.intent, "intent_info": result.intent_info,
            "entities": result.entities, "template_id": result.template_id,
            "cypher": result.cypher, "params": result.params, "rows": result.rows,
            "reply": result.reply, "prediction": result.prediction,
            "models": [{"model": a["model"], "prompt": a["prompt"], "answer": a["text"],
                        "error": a["error"], "latency_s": a["latency_s"],
                        "used_fallback": a["used_fallback"],
                        "input_tokens": a["input_tokens"], "output_tokens": a["output_tokens"]}
                       for a in result.answers],
        }
