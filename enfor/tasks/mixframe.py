"""Scenes that mix frames: MixFrame (generated; template text, free prose, direction-only minimal pairs) and HumanFrame
(150 scenes written by people, 200 questions). Relations are stated in compass terms, in the relatum's own frame or
from a third person's point of view; facings are stated, tied to another facing, or left out. Every relation is read
direction-only (enfor.solvers.directions); the CoT prompt states this reading.

A minimal pair shares every facing sentence and differs in one relation sentence: the "answerable" member has a frame
on the question path that a cycle, a tie or the question's own frame fixes; the "unknown" member does not. The pair
column scores the share of pairs with the exact pattern (the answerable member's answer and Unknown on the other)."""

import json
import re

from enfor.env import DATA_DIR
from enfor.solvers import directions
from enfor.tasks.common import last_object

COLUMNS = {
    "mf_template": "mixframe/template.json",
    "mf_prose": "mixframe/prose.json",
    "mf_pairs": "mixframe/pairs.json",
    "humanframe": "humanframe/humanframe.jsonl",
}
UNKNOWN = directions.UNKNOWN

CONV = (
    "Conventions: each person faces north, east, south or west. 'A is in front of B', 'behind B', 'on B's left' and "
    "'on B's right' are seen from B's own facing. 'From C's point of view, A is to the left of B' means that A is to "
    "the left of B for someone facing the way C faces. A relation gives only a direction, at some unstated distance; "
    "a direction it does not mention is level: 'A is due east of B' or 'A is on B's left' means A is exactly level "
    "with B along the other axis. Distances in different sentences are independent of each other. The answer is "
    "determined only if it is the same for every arrangement and every facing that agree with the text."
)
ANSWERS = (
    "Answer with one of: north, south, east, west, north-east, north-west, south-east, south-west, same place (for a "
    "compass question) or front, behind, left, right, front-left, front-right, behind-left, behind-right, same place "
    "(for a question from a person's own point of view), or 'cannot be determined'."
)
COT_SYSTEM = (
    "Answer the question about the people in the scene. " + CONV + " Think step by step, then end with "
    "'Answer: <answer>'. " + ANSWERS
)
PARSER_SYSTEM = (
    "Transcribe the scene; do not answer and do not convert directions. Reply with only a JSON object:\n"
    '{"facings": {person: "north" | "east" | "south" | "west" | {"same_as": person} | {"opposite_of": person} | null},\n'
    ' "relations": [[A, [words], B, frame]],\n'
    ' "question": {"target": person, "reference": person, "frame": "compass" | "own"}}\n'
    'A relation [A, [words], B, frame] says where A is relative to B. frame is "compass" for compass directions '
    '(words from north, south, east, west), "own" when the words are seen from B\'s own facing (words from front, '
    'behind, left, right), or {"viewer": C} when the text says the relation is seen from C\'s point of view (words '
    "from left, right). Copy the words as stated, without rotating them. List every person in facings; use null when "
    'the text does not state a person\'s facing. For the question, frame is "compass" for a compass question and '
    '"own" for a question from the reference\'s own point of view.'
)
PARSER_SHOT = (
    "Ana faces east, and Bo stands in front of her, a little to her left. Cy is due south of Bo. Cy faces the "
    "opposite way from Dee, who is somewhere behind Ana. From Dee's point of view, Eli is to the right of Cy.\n"
    "In compass terms, in which direction is Eli from Ana?",
    {
        "facings": {"Ana": "east", "Bo": None, "Cy": {"opposite_of": "Dee"}, "Dee": None, "Eli": None},
        "relations": [
            ["Bo", ["front", "left"], "Ana", "own"],
            ["Cy", ["south"], "Bo", "compass"],
            ["Dee", ["behind"], "Ana", "own"],
            ["Eli", ["right"], "Cy", {"viewer": "Dee"}],
        ],
        "question": {"target": "Eli", "reference": "Ana", "frame": "compass"},
    },
)
# HumanFrame scenes include objects with a front (a chair, a van) and the statement "A faces B", which the parser
# records as a relation
FACES_PARSE = ' A sentence saying that A faces B or looks straight at B is the relation [B, ["front"], A, "own"].'


def with_objects(text):
    """A MixFrame prompt widened from people to people and objects (HumanFrame)."""
    for old, new in (
        ("every person in facings", "every person or object in facings"),
        ("{person: ", "{name: "),
        ('"target": person, "reference": person', '"target": name, "reference": name'),
        ("about the people in the scene", "about the people and objects in the scene"),
        ("each person faces north", "each person or object faces north"),
        ("person's own point of view", "person's or object's own point of view"),
    ):
        text = text.replace(old, new)
    return text


def items(column):
    path = DATA_DIR / COLUMNS[column]
    if column != "humanframe":
        return json.load(open(path))
    X = []  # one item per question
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            for i, q in enumerate(r["questions"]):
                X.append(
                    dict(
                        key=f"hf{r['id']}_{i}",
                        prose=r["scene"],
                        question=q["q"],
                        gold=q["answer"],
                        writer=r["writer"],
                        qframe=q["type"],
                    )
                )
    return X


def gold(column, x):
    return x["gold"]


def _user(x):
    context = x.get("prose") or " ".join(x["facts"])
    return f"{context}\n{x['question']}"


def parser_prompt(column, X):
    system = with_objects(PARSER_SYSTEM) + FACES_PARSE if column == "humanframe" else PARSER_SYSTEM
    prefix = [{"role": "user", "content": PARSER_SHOT[0]}, {"role": "assistant", "content": json.dumps(PARSER_SHOT[1])}]
    return dict(system=system, prefix=prefix, requests=[(x["key"], _user(x)) for x in X], effort="low", max_tokens=4096)


def cot_prompt(column, X):
    system = with_objects(COT_SYSTEM) if column == "humanframe" else COT_SYSTEM
    return dict(system=system, prefix=[], requests=[(x["key"], _user(x)) for x in X], effort="low", max_tokens=8192)


def decide(column, text, x):
    return directions.decide(last_object(text))


def read_cot(column, text, x):
    t = (text or "").lower().replace("‑", "-").replace("**", "")
    m = re.findall(
        r"answer:\s*(cannot be determined|undetermined|same place|north-east|north-west|south-east|south-west|"
        r"northeast|northwest|southeast|southwest|front-left|front-right|behind-left|behind-right|north|south|east|"
        r"west|front|behind|left|right)",
        t,
    )
    if not m:
        return None
    a = m[-1]
    if a in ("cannot be determined", "undetermined"):
        return UNKNOWN
    return {
        "northeast": "north-east",
        "northwest": "north-west",
        "southeast": "south-east",
        "southwest": "south-west",
    }.get(a, a)


def metric(column, X, pred):
    """Accuracy; for the minimal pairs, the share of pairs with the exact pattern."""
    if column != "mf_pairs":
        return sum(pred.get(x["key"]) == x["gold"] for x in X) / len(X)
    pairs = {}
    for x in X:
        pairs.setdefault(x["pair"], {})[x["kind"]] = x
    exact = sum(
        pred.get(p["answerable"]["key"]) == p["answerable"]["gold"] and pred.get(p["unknown"]["key"]) == UNKNOWN
        for p in pairs.values()
    )
    return exact / len(pairs)


# ---------------------------------------------------------------------------------------------- gold-label check
_FACING = re.compile(r"^(\w+) faces (north|east|south|west|the same way as (\w+)|the opposite way from (\w+))\.$")
_COMPASS = re.compile(r"^(\w+) is (?:due )?([a-z-]+) of (\w+)\.$")
_VIEWER = re.compile(r"^From (\w+)'s point of view, (\w+) is to the (left|right) of (\w+)\.$")
_OWN = re.compile(r"^(\w+) is (in front of|behind) (\w+)(?: and on their (left|right))?\.$")
_SIDE = re.compile(r"^(\w+) is on (\w+)'s (left|right)\.$")
_QUESTION = re.compile(
    r"^(?:In compass terms, in which direction is (\w+) from (\w+)|From (\w+)'s own point of view, "
    r"where is (\w+))\?$"
)


def template_record(x):
    """The parse of a template item, read from its sentences with the generator's grammar."""
    facings, relations = {}, []
    for s in x["facts"]:
        if m := _FACING.match(s):
            facings[m[1]] = {"same_as": m[3]} if m[3] else {"opposite_of": m[4]} if m[4] else m[2]
        elif m := _VIEWER.match(s):
            relations.append([m[2], [m[3]], m[4], {"viewer": m[1]}])
        elif m := _SIDE.match(s):
            relations.append([m[1], [m[3]], m[2], "own"])
        elif m := _OWN.match(s):
            relations.append(
                [m[1], ["front" if m[2] == "in front of" else "behind"] + ([m[4]] if m[4] else []), m[3], "own"]
            )
        elif m := _COMPASS.match(s):
            relations.append([m[1], m[2].split("-"), m[3], "compass"])
        else:
            raise ValueError(f"not a template sentence: {s}")
    m = _QUESTION.match(x["question"])
    question = (
        dict(target=m[1], reference=m[2], frame="compass") if m[1] else dict(target=m[4], reference=m[3], frame="own")
    )
    return {"facings": facings, "relations": relations, "question": question}


def check_gold(column):
    """Number of template items whose gold label differs from the solver's decision on the item's own sentences."""
    return sum(directions.decide(json.dumps(template_record(x))) != x["gold"] for x in items(column))
