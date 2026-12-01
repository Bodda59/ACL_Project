"""Rule-based classifier: an ordered list of rules over the masked message. First match wins.

Rules see placeholders (<driver>, <team>, <circuit>, <gp>, <year>, <range>) instead of
names, so they work for every driver and team. The order resolves the confusable pairs.

Adapted from an earlier family/operation baseline (decision statuses, follow-up handling),
in git history at b1091db. Tune only on explicitly marked development examples;
the final evaluation questions must remain separate.
"""
import re

from acl_ms3.understanding.issues import issue_question

from acl_ms3.understanding.intents import (LABELS, OUT_OF_SCOPE_CUES, Decision, is_elliptical,
                                          metadata_request, outside_f1, family_label)


def _has(text: str, pattern: str) -> bool:
    return re.search(pattern, text) is not None


METRIC = (r"\bpoints?\b|\bwins?\b|\bwon\b|\bvictor\w+|\bpodiums?\b|\bstarts?\b|\bstarted\b|\bfinish\w*"
          r"|\bdnfs?\b|\bretire\w*|\bfastest laps?\b|\braces?\b|\baverage\b|\brecord\b|\breliab\w+"
          r"|\bfailures?\b|\blaps\b|\bresults?\b")


def question_kind(t: str) -> tuple[str, str] | None:
    """t: masked, normalised message. Returns (intent, rule name) or None."""
    if issue_question(t):
        return "recorded_issues", "recorded issue/incident wording"
    drivers, teams = t.count("<driver>"), t.count("<team>")
    subject = drivers or teams
    race_named = "<gp>" in t or ("<circuit>" in t and "<year>" in t)
    counting = _has(t, r"\bhow many (?:\w+ )?(?:wins?|podiums?|points?|races?|times?|poles?)\b")

    if _has(t, r"\bpredict\w*|\bforecast\w*|\bprobability\b|\bchances?\b|\blikely to\b|\bodds\b") \
            or _has(t, r"^(?:please )?will\b.*\b(?:podium|top three|top 3)\b"):
        return "podium_prediction", "prediction wording"
    if (_has(t, r"\bpits?\b|\bpitted\b|\bpit ?stops?\b")
            or (_has(t, r"\bstops?\b") and (race_named or subject or _has(t, r"\bdrivers?\b|\brace\b")))):
        return "pit_stops", "pit wording"
    # A two-entrant comparison remains head-to-head even when its metric is qualifying.
    if (drivers >= 2 or teams >= 2) and _has(
            t, r"\bvs\b|\bversus\b|\bcompar\w+|\bahead\b|\bbetter\b|\bbeat\w*|\bor\b|\bbetween\b|\bmore\b"
               r"|\bhead to head\b|\bagainst\b"):
        return "head_to_head", "two entities of one type with a comparison"
    if subject and _has(t, r"\bcompar\w*|\bversus\b|\bvs\b|\bagainst\b") and _has(
            t, r"\banother (?:driver|team|constructor)\b"):
        return "head_to_head", "comparison with a missing second entrant"
    if _has(t, r"\bpoles?\b|\bqualif\w+|\bq[123]\b|\bgrid\b|\bfront row\b"
               r"|\bgain\w* (?:the )?(?:most )?(?:places|positions)\b|\b(?:places|positions)\b.*\bgain\w*"
               r"|\bmade up\b.*\b(?:places|positions)\b"):
        if not subject and "<year>" not in t and _has(t, r"\bmost poles?\b|\bmost pole positions?\b"):
            return "records_rankings", "most poles, no driver or season"
        return "qualifying_grid", "qualifying or grid wording"
    if _has(t, r"\bhead to head\b|\bteammates?\b"):
        return "head_to_head", "head-to-head wording"
    if not subject and _has(t, r"\bdrivers\b") and _has(t, r"\bborn\b|\bbirth\b"):
        return "driver_info", "driver birth-date search"
    if (not subject and "<year>" in t and not race_named
            and _has(t, r"\b(?:list|show)\b.*\b(?:races|winners)\b|\bwho won (?:each|every)\b")):
        return "season_overview", "season calendar or race winners"
    if race_named and not counting and _has(
            t, r"\bwon\b|\bwinn\w+|\bwin\b|\bpodium\b|\bfinish\w*|\bresults?\b|\bclassification\b|\bretire\w*"
               r"|\bfastest lap\b|\btop \w+|\bwhen\b|\bround\b|\bwhere\b|\bpoints?\b|\bheld\b|\bscored\b"):
        return "race_result", "one named race"
    if _has(t, r"\bwho won\b") and "<year>" in t and not subject:
        return "race_result", "who won, race not named"
    if not subject and _has(
            t, r"\bcalendar\b|\brounds?\b|\bchanged teams\b|\b(?:switch|swap)\w* teams\b"
               r"|\bdrivers\b.*\bteams?\b.*\bchang\w*\b|\bdrivers\b.*\bdifferent\b.*\bteams?\b"
               r"|\bchampion(?:ship)?\b|\b(?:races|drivers|teams|constructors)\b.*(?:<year>|\bseason\b)"
               r"|\bmost\b.*\bpoints\b.*<year>|\b(?:leader|led)\b.*<year>|<year> season\b"):
        if "<circuit>" not in t:
            return "season_overview", "about a season"
    if not subject and "<gp>" not in t and _has(
            t, r"\bmost\b|\brecords?\b|\ball time\b|\bever\b|\bleaderboard\b|\bin history\b"
               r"|\brank(?:ing)?s?\b|\btop (?:\d+|three|five|ten) (?:drivers|teams)\b"
               r"|\byoungest\b.*\bwinner\b|\boldest\b.*\bwinner\b") \
            and not _has(t, r"\bcircuits?\b.*\bcountr|\bcountr\w+\b.*\bcircuits?\b"):
        return "records_rankings", "superlative over many drivers or teams"
    if not subject and ("<circuit>" in t or "<gp>" in t or "<country>" in t
                        or _has(t, r"\bcircuits?\b|\btracks?\b")) and _has(
            t, r"\bwhere\b|\blocat\w+|\bcountr\w+|\bcity\b|\baltitude\b|\bhigh\w*\b|\bcoordinates\b"
               r"|\bcircuits?\b|\btracks?\b|\bheld\b|\bhost\w+|\bhow many\b|\bprofile\b|\btell me about\b"):
        return "circuit_info", "about a place"
    if teams and not drivers and _has(t, r"\bpoints?\b|\bwins?\b|\bwon\b|\bvictor\w*|\bpodiums?\b"
                                      r"|\breliab\w*|\bretire\w*|\bfailures?\b"):
        return "constructor_stats", "team performance measure, including driver points splits"
    if not drivers and (teams or ("<nationality>" in t and _has(t, r"\bteams?\b|\bconstructors?\b"))
                        or _has(t, r"\bconstructors\b")) and _has(
            t, r"\bnationality\b|\bnational\w*|\bprofile\b|\bwho (?:drove|raced|drives)\b|\bdrivers?\b"
               r"|\bfirst (?:race|raced|season|enter(?:ed)?)\b|\blast (?:race|season)\b|\bdebut\w*|\btell me about\b"
               r"|\bwhich (?:teams|constructors)\b|\bwhere is\b.*\bfrom\b|\bcountry\b|\b<nationality>\b"):
        return "constructor_info", "about a team"
    if (drivers or "<nationality>" in t) and _has(
            t, r"\bnationality\b|\bborn\b|\bbirth\w*|\bhow old\b|\bage\b|\bcode\b|\bnumber\b(?! of)"
               r"|\bprofile\b|\bwho is\b|\bteams? (?:did|has|does)\b|\b(?:drive|drove|driven|raced) for\b"
               r"|\bdebut\w*|\b(?:first|last) race\b|\bcareer span\b|\bwhere is\b.*\bfrom\b|\btell me about\b"
               r"|\b(?:which|list|how many) .*drivers\b|<nationality> drivers"):
        return "driver_info", "about who a driver is"
    if drivers and _has(t, METRIC):
        return "driver_stats", "one driver and a performance measure"
    if teams and _has(t, METRIC):
        return "constructor_stats", "one team and a performance measure"
    return None


def match(t: str) -> tuple[str, str] | None:
    found = question_kind(t)
    return (family_label(found[0], t), found[1]) if found else None


def classify(extraction, cached_intent: str | None = None) -> Decision:
    t = extraction.masked

    def decide(intent, status, reason):
        return Decision(intent, status, "rules", reason)

    if metadata_request(extraction):
        return decide("out_of_scope", "gate", "metadata browsing is not supported")
    if OUT_OF_SCOPE_CUES.search(t):
        return decide("out_of_scope", "gate", "unsupported-topic cue")
    # Generic words such as "predict" are also used outside Formula 1.
    if outside_f1(extraction) and not is_elliptical(t):
        return decide("out_of_scope", "gate", "no Formula 1 entity or wording")
    found = match(t)
    if found:
        return decide(found[0], "classified", found[1])
    if cached_intent in LABELS and (is_elliptical(t) or extraction.pronoun):
        return decide(cached_intent, "follow_up", "no new intent: keeping the cached one")
    return decide(None, "unsure", "no rule matched")
