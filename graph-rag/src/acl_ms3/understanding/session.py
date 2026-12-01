"""Per-user conversation state. Filled only from user messages, never from result rows.

`last`    latest value of every slot the user has named (fills required slots and pronouns).
`context` the slots of the last accepted question (inherited by "And in 2020?").
Optional filters are inherited only by elliptical follow-ups, never by a new full question.
"""
import uuid
from dataclasses import dataclass, field

# Naming a slot on the left removes the slots on the right.
REPLACES = {
    "year": ("year_from", "year_to"),
    "year_from": ("year",),
    "year_to": ("year",),
    "gp_name": ("circuit_id",),
    "circuit_id": ("gp_name",),
}


def merge(base: dict, named: dict) -> dict:
    """New slot values replace only the slots they name."""
    out = dict(base)
    for slot in named:
        for other in REPLACES.get(slot, ()):
            if other not in named:
                out.pop(other, None)
    out.update(named)
    return out


@dataclass
class Session:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    intent: str | None = None
    context: dict = field(default_factory=dict)
    last: dict = field(default_factory=dict)
    surname_choices: dict = field(default_factory=dict)   # "hamilton" -> driver id
    pending: dict | None = None                           # unanswered clarification
    template_id: str | None = None                        # last query run
    cue: str = ""                                         # its masked wording, for follow-ups
    query_options: dict = field(default_factory=dict)      # last query's limit, direction and participant kind
    stale: bool = False   # the last question failed, so a short follow-up has nothing to attach to

    def remember(self, intent: str, slots: dict, template_id: str | None = None, cue: str = "",
                 *, query_options: dict | None = None):
        self.intent = intent
        self.context = dict(slots)
        self.last = merge(self.last, slots)
        self.template_id, self.cue, self.stale = template_id, cue, False
        self.query_options = dict(query_options or {})

    def snapshot(self, label) -> dict:
        """What the interface shows. label: function(slot, value) -> readable text."""
        return {
            "intent": self.intent,
            "query_options": dict(self.query_options),
            "slots": {s: {"value": v, "label": label(s, v)} for s, v in self.last.items()},
            "surname_choices": {s: {"value": v, "label": label("driver_id", v)}
                                for s, v in self.surname_choices.items()},
        }
