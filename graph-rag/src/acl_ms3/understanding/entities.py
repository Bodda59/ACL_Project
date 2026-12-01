"""Entity extraction: longest-phrase matching against the gazetteer, plus patterns for years.

Extraction only finds mentions and their candidates. It never picks between candidates:
`narrow` removes those that did not race at the named time, and the pipeline asks if more
than one remains.
"""
import re
from dataclasses import dataclass, field

from acl_ms3.understanding.gazetteer import Gazetteer, normalise

FIRST_YEAR, LAST_YEAR = 1950, 2024
YEAR = r"(\d{4})"  # Preserve out-of-coverage years; retrieval should return no data, not drop the filter.
PRONOUNS_PERSON = {"he", "him", "his", "she", "her", "hers"}
PRONOUNS_PLURAL = {"they", "them", "their"}
PLACEHOLDER = {"driver": "<driver>", "constructor": "<team>", "driver_or_team": "<driver_or_team>", "circuit": "<circuit>",
               "gp": "<gp>", "nationality": "<nationality>", "country": "<country>"}
# When one phrase has several kinds, the first listed kind is used.
KIND_ORDER = ("gp", "constructor", "driver", "circuit", "country", "nationality")
MAX_WORDS = 7
ORDINALS = {w: i for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}


@dataclass
class Mention:
    kind: str
    text: str          # normalised phrase, also the key for remembered surname choices
    candidates: list


@dataclass
class Extraction:
    mentions: list[Mention] = field(default_factory=list)
    year: int | None = None
    year_from: int | None = None
    year_to: int | None = None
    top_n: int | None = None
    grid: int | None = None
    pronoun: str | None = None   # "person" or "plural"
    round: int | None = None
    masked: str = ""             # entities replaced by placeholders, for the classifiers
    errors: list[str] = field(default_factory=list)

    def of(self, kind: str) -> list[Mention]:
        return [m for m in self.mentions if m.kind == kind]

    @property
    def has_entity(self) -> bool:
        return bool(self.mentions or self.year or self.year_from or self.year_to or self.round)


def _years(text: str) -> tuple[dict, str]:
    """Return year slots and the text with year expressions replaced by <year> / <range>."""
    rules = (
        (rf"\b(?:between|from|since) {YEAR} (?:and|to|until|through) {YEAR}\b",
         lambda m: {"year_from": int(m[1]), "year_to": int(m[2])}),
        (rf"\b{YEAR} (?:to )?{YEAR}\b",   # "2014-2021" after punctuation removal
         lambda m: {"year_from": int(m[1]), "year_to": int(m[2])}),
        (rf"\bsince {YEAR}\b", lambda m: {"year_from": int(m[1]), "year_to": LAST_YEAR}),
        (rf"\bafter {YEAR}\b", lambda m: {"year_from": int(m[1]) + 1, "year_to": LAST_YEAR}),
        (rf"\bbefore {YEAR}\b", lambda m: {"year_from": FIRST_YEAR, "year_to": int(m[1]) - 1}),
        (r"\bthe (19[5-9]0|20[0-2]0)s\b",
         lambda m: {"year_from": int(m[1]), "year_to": int(m[1]) + 9}),
    )
    for pattern, slots in rules:
        match = re.search(pattern, text)
        if match:
            found = slots(match)
            if (found["year_from"] > found["year_to"]
                    and not re.match(r"(?:before|after|since)\b", match[0])):
                found = {"year_from": found["year_to"], "year_to": found["year_from"]}
            return found, text[:match.start()] + "<range>" + text[match.end():]
    years = re.findall(rf"\b{YEAR}\b", text)
    if len(years) >= 2:   # "2020 and 2021": two seasons, kept as a range
        a, b = sorted(map(int, years[:2]))
        return {"year_from": a, "year_to": b}, re.sub(rf"\b{YEAR}\b", "<year>", text)
    if years:
        return {"year": int(years[0])}, re.sub(rf"\b{YEAR}\b", "<year>", text)
    return {}, text


def _grid(text: str) -> int | None:
    if re.search(r"\bfrom (?:the )?pole\b|\bon pole\b", text):
        return 1
    match = re.search(r"\b(?:from|grid|starting|starts|started)(?: position| slot| in)? p ?(\d{1,2})\b"
                      r"|\b(?:starting|starts|grid position|grid slot)(?: from| in)? (\d{1,2})(?:st|nd|rd|th)?\b",
                      text)
    if match:
        return int(match[1] or match[2])
    match = re.search(r"\b(?:starting|starts) (?:from )?(?:in )?(" + "|".join(ORDINALS) + r")\b", text)
    return ORDINALS[match[1]] if match else None


def extract(message: str, gaz: Gazetteer) -> Extraction:
    text = normalise(message)
    tokens = text.split()
    capitalised = {normalise(w) for i, w in enumerate(re.findall(r"[^\W\d_]+", message))
                   if i > 0 and w[0].isupper() and not message.isupper()}
    out = Extraction()
    if not text:
        out.errors.append("Please enter a question.")
    if re.search(r"\b(?:excluding|except|without|other than)\b|\bnot (?:at|in|for|with)\b", text):
        out.errors.append("Exclusion filters are not supported yet. Please ask using a positive filter.")
    if re.search(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", message):
        out.errors.append("Full calendar-date filters are not supported here. Please use a season year.")
    if re.search(r"\b(?:from|grid(?: position)?|starting(?: from)?)\s+(?:p\s*)?[-−]\s*\d+", message, re.I):
        out.errors.append("A starting position cannot be negative. Please supply a positive numbered position.")

    pieces, i = [], 0
    while i < len(tokens):
        for size in range(min(MAX_WORDS, len(tokens) - i), 0, -1):
            phrase = " ".join(tokens[i:i + size])
            kinds = gaz.phrases.get(phrase)
            if not kinds:
                continue
            if size == 1 and phrase in gaz.common_words and phrase not in capitalised:
                continue
            if "driver" in kinds and "constructor" in kinds:
                if phrase in gaz.team_words:
                    kinds = {"constructor": kinds["constructor"]}
            kind = next(k for k in KIND_ORDER if k in kinds)
            candidates = list(kinds[kind])
            if kind == "constructor" and "driver" in kinds:   # genuinely either: keep both
                kind, candidates = "driver_or_team", (
                    [("driver", x) for x in kinds["driver"]]
                    + [("constructor", x) for x in kinds["constructor"]])
            out.mentions.append(Mention(kind, phrase, candidates))
            pieces.append(PLACEHOLDER.get(kind, "<team>"))
            i += size
            break
        else:
            pieces.append(tokens[i])
            i += 1

    # Capitalized known codes also work in an entirely uppercase question.
    for code in re.findall(r"\b[A-Z]{3}\b", message):
        key = code.casefold()
        if code in gaz.codes and key in pieces:
            pieces[pieces.index(key)] = "<driver>"
            out.mentions.append(Mention("driver", key, list(gaz.codes[code])))
    for key in re.findall(r"\bcode\s+([a-z]{3})\b", text):
        if key.upper() in gaz.codes and key in pieces:
            pieces[pieces.index(key)] = "<driver>"
            out.mentions.append(Mention("driver", key, list(gaz.codes[key.upper()])))

    # In a comparison with a definite driver, a shared driver/team surname such
    # as Prost must not make the classifier see one driver and one team.
    # Candidates stay unresolved; the pipeline still handles name resolution.
    ambiguous_word = "<driver>" if out.of("driver") else "<team>"
    masked = " ".join(ambiguous_word if p == "<driver_or_team>" else p for p in pieces)
    slots, masked = _years(masked)
    out.year, out.year_from, out.year_to = (slots.get(k) for k in ("year", "year_from", "year_to"))

    top = re.search(r"\btop\s+([-−]?\d+|three|five|ten)\b", message.casefold())
    if top:
        if len(top[1]) <= 3 or top[1] in ("three", "five", "ten"):
            out.top_n = {"three": 3, "five": 5, "ten": 10}.get(top[1]) or int(top[1].replace("−", "-"))
        if out.top_n is None or not 1 <= out.top_n <= 25:
            out.errors.append("Please choose a top-N count between 1 and 25.")
    out.grid = _grid(text)
    round_match = re.search(r"\bround\s+([-−]?\d+)\b", message, re.I)
    if round_match and len(round_match[1]) > 5:
        out.errors.append("Please supply a reasonable positive round number.")
    else:
        out.round = int(round_match[1].replace("−", "-")) if round_match else None
    if out.round is not None and out.round <= 0:
        out.errors.append("A round number must be positive.")
    for kind, name in (("gp", "Grand Prix"), ("circuit", "circuit")):
        if len({tuple(m.candidates) for m in out.of(kind)}) > 1:
            out.errors.append(f"Please ask about one {name} at a time.")

    words = set(masked.split())
    if words & PRONOUNS_PERSON:
        out.pronoun = "person"
        masked = " ".join("<driver>" if w in PRONOUNS_PERSON else w for w in masked.split())
    elif words & PRONOUNS_PLURAL and not (
            words & PRONOUNS_PLURAL == {"their"}
            and re.search(r"\b(?:drivers|teams|constructors)\b", masked.split("their", 1)[0])):
        # "drivers and their reasons" refers to this sentence, not a cached team.
        # Standalone "their", "they" and "them" still need conversation context.
        out.pronoun = "plural"
    out.masked = masked
    return out


def narrow(kind: str, candidates: list, gaz: Gazetteer, *, race_ids=None, years=None) -> list:
    """Keep candidates that raced in the named race, season or range.

    With no time information, or if the filter would remove everyone, all candidates stay.
    """
    if len(candidates) < 2 or (race_ids is None and years is None):
        return list(candidates)
    if kind == "driver":
        if race_ids is not None:
            kept = [c for c in candidates if gaz.drivers[c]["race_ids"] & set(race_ids)]
        else:
            kept = [c for c in candidates if gaz.drivers[c]["years"] & set(years)]
    else:
        table = gaz.constructors if kind == "constructor" else gaz.circuits
        if years is None:
            years = {gaz.races[r]["year"] for r in race_ids}
        kept = [c for c in candidates if set(table[c]["years"]) & set(years)]
    return kept or list(candidates)


def find_races(gaz: Gazetteer, year: int, gp_name: str | None = None,
               circuit_id: int | None = None) -> list[int]:
    """Race ids for a Grand Prix name or a circuit in one season."""
    return [r["id"] for r in gaz.races.values()
            if r["year"] == year
            and (r["name"] == gp_name if gp_name else r["circuit_id"] == circuit_id)]
