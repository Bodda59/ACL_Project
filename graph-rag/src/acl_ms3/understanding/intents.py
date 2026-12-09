"""The label set, shared by both classifiers, and the shared decision rules."""
import re
from dataclasses import dataclass, field

LABELS = (
    "driver_performance", "constructor_performance", "head_to_head", "race_circuit_facts",
    "qualifying_grid", "pit_stops", "season_overview", "recorded_issues",
    "podium_prediction", "out_of_scope",
)


def family_label(question_kind: str, text: str = "") -> str:
    """Map deterministic question subtypes onto the ten public families."""
    if question_kind in ("driver_stats", "driver_info"):
        return "driver_performance"
    if question_kind in ("constructor_stats", "constructor_info"):
        return "constructor_performance"
    if question_kind in ("race_result", "circuit_info"):
        return "race_circuit_facts"
    if question_kind == "records_rankings":
        return ("constructor_performance" if re.search(r"\b(?:teams?|constructors?)\b", text)
                else "driver_performance")
    return question_kind


def metadata_request(extraction) -> bool:
    """Metadata browsing was removed; do not route it to an F1 statistics query.

    Named driver/team/race facts remain valid when the question happens to
    mention the dataset. Standalone record counts/coverage/status catalogues do not.
    """
    text = extraction.masked
    participant = "<driver>" in text or "<team>" in text
    event = "<gp>" in text or ("<circuit>" in text and "<year>" in text)
    if participant or event:
        return False
    if re.search(r"\bstatus (?:descriptions?|codes?|list)\b|\bstatuses\b.*\b(?:mention|contain|recorded)", text):
        return True
    return bool(re.search(
        r"\bdatabase\b|\bdataset\b|\bknowledge graph\b|\bdata (?:available|cover\w*)\b"
        r"|\b(?:pit ?stops?|qualifying|results?) data\b.*\b(?:available|coverage)\b"
        r"|\b(?:earliest|latest|first|last) year\b.*\b(?:data|records?)\b", text))

# Topics the graph cannot answer. "engine failure" must stay in scope.
OUT_OF_SCOPE_CUES = re.compile(
    r"\bsprint|\bofficial\b.*\bstandings\b|\bstandings\b.*\bofficial\b|\blap time on lap\b"
    r"|\bfp[123]\b|\bpractice\b|\bty(?:re|ire)s?\b(?!\s+(?:failures?|problems?|issues?|punctures?)\b)|\bcompounds?\b|\bweather\b|\brain\w*\b|\bwas .* wet\b"
    r"|\bsafety cars?\b|\bred flags?\b|\bwhy\b.*\bpenalt|\bwhich engine\b(?!\s+failures?\b)|\bengine supplier\b"
    r"|\b(?:suppl\w*|provid\w*)\b.*\bengines?\b|\bengines?\b.*\b(?:suppl\w*|manufactur\w*)\b"
    r"|\bteam principal\b|\bsalar\w+|\bearns?\b|\bcontract\w*|\bnews\b|\bradio\b"
    r"|\bhow long is\b|\blap length\b|\bgreatest\b|\bin your opinion\b|\bdo you think\b|\brecipes?\b"
    # General knowledge and other sports: nothing in the graph can answer these.
    r"|\bcapital of\b|\bpresident\b|\bprime minister\b|\bpopulation\b|\bcurrency\b|\bwhat language\b"
    r"|\bhow tall\b|\bweigh(?:s|t)?\b|\bfifa\b|\bworld cup\b|\bchampions league\b|\bpremier league\b"
    r"|\bfootball\b|\bsoccer\b|\bnba\b|\bnfl\b|\bolympic\w*|\bjokes?\b")

# Supported-domain vocabulary: "who won" or "points" alone is not enough evidence.
F1_WORDS = re.compile(
    r"\b(?:f1|formula|grands? prix|gp|race[sd]?|racing|drivers?|constructors?|teams?|circuits?|tracks?"
    r"|seasons?|championships?|podiums?|poles?|qualif\w*|grid|pit ?stops?|pitted|laps?"
    r"|retirements?|dnfs?|database|dataset|knowledge graph|status|statuses|leaderboards?)\b")

_ELLIPTICAL_START = re.compile(r"^(?:and|what about|how about|same for|also)\b")
_FILLER = {"in", "at", "for", "the", "and", "what", "about", "how", "same", "also", "of", "with", "then"}


@dataclass
class Decision:
    intent: str | None
    status: str                    # classified | follow_up | gate | unsure
    method: str                    # rules | embedding
    reason: str
    scores: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"method": self.method, "status": self.status, "reason": self.reason,
                "scores": self.scores}


def is_elliptical(masked: str) -> bool:
    """'And in 2020?', 'What about Norris?', '2021?': only entities and filler words."""
    start = _ELLIPTICAL_START.search(masked)
    if start and not re.search(
            r"\b(?:how many|how much|who|which|where|when|what is|what was|give|show|list|tell|compare|rank)\b",
            masked[start.end():]):
        return True
    words = masked.split()
    return bool(words) and all(w.startswith("<") or w in _FILLER for w in words)


# A country or a nationality on its own proves nothing: "What is the capital of France?"
# names a country but has no Formula 1 content.
WEAK_ENTITY_KINDS = {"country", "nationality"}


def outside_f1(extraction) -> bool:
    """Gate evidence that does not depend on similarity: no F1 entity, no F1 word, no pronoun.

    A country or nationality alone does not count as an F1 entity; the question needs another
    F1 sign (a driver, team, circuit, race, season, or a word such as "circuit" or "drivers").
    """
    strong_entity = (any(m.kind not in WEAK_ENTITY_KINDS for m in extraction.mentions)
                     or bool(extraction.year or extraction.year_from or extraction.year_to
                             or extraction.round))
    return (not strong_entity and not extraction.pronoun
            and not F1_WORDS.search(extraction.masked))
