"""Explicit recorded-status filters; these are labels, not inferred failure causes."""
import json
import re

from acl_ms3.config import DATA

STATUS_ROWS = json.loads((DATA / 'issue_statuses.json').read_text(encoding='utf-8'))['statuses']
GROUPS = {r['status']: r['group'] for r in STATUS_ROWS}
FAMILIES = {r['status']: r['mechanical_family'] for r in STATUS_ROWS}
AMBIGUOUS = [r['status'] for r in STATUS_ROWS if r['ambiguous']]
ALL_STATUSES = list(GROUPS)
ISSUE_STATUSES = [s for s, g in GROUPS.items() if g != 'classified_finish']

CUES = re.compile(
    r"\bfail\w*|\bproblems?\b|\bissues?\b|\bfault\w*|\bmalfunction\w*|\bincidents?\b"
    r"|\bcollisi\w*|\bcrash\w*|\baccidents?\b|\bdisqualif\w*|\bwithdr\w*"
    r"|\bretir\w*|\bdnfs?\b|\bdid not finish\b|\bnon finishers?\b|\bfinishing status\b"
    r"|\bstatus\b.*\b(?:recorded|for|at)\b")


def issue_question(text: str) -> bool:
    return bool(CUES.search(text) or status_filter(text)) and not re.search(r'\bcareer\b', text)


def status_filter(text: str) -> list[str] | None:
    """Exact recorded labels, or an explicitly requested broad group. None = no new filter."""
    for family in sorted(set(filter(None, FAMILIES.values())), key=len, reverse=True):
        if family.replace('_', ' ') in text:
            return [status for status, group in FAMILIES.items() if group == family]
    aliases = {'disqualifications?': 'Disqualified', 'withdrawals?': 'Withdrew',
               'collisions': 'Collision', 'accidents': 'Accident', 'punctures': 'Puncture',
               'tyres?': 'Tyre', 'tires?': 'Tyre'}
    for pattern, status in aliases.items():
        text = re.sub(r'\b'+pattern+r'\b', status.casefold(), text)
    if re.search(r'\bmechanical\b', text) and not re.search(r'\bstatus mechanical\b', text):
        return [s for s, group in GROUPS.items() if group == 'mechanical']
    if re.search(r'\baccident and collision\b|\bcrashes\b', text):
        return [s for s, group in GROUPS.items() if group == 'accident_collision']
    selected = []
    remaining = text
    for status in sorted(ISSUE_STATUSES, key=len, reverse=True):
        word = status.casefold()
        if status in ('Retired', 'Mechanical') and not re.search(r'\bstatus '+word+r'\b', text):
            continue
        pattern = r'\b'+re.escape(word)+r'\b'
        if re.search(pattern, remaining):
            selected.append(status)
            remaining = re.sub(pattern, ' ', remaining)
    return sorted(selected) or None
