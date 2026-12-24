"""The matched converter, the paper's control for who rotates.

It receives the same text as EnFoR and is decided by the same solvers with the same CoT fallback, but the LLM converts
every relation whose frame has a stated facing into one absolute frame. A relation that cannot be converted stays in
its stated frame, so the record carries the same information as EnFoR's parse and only the rotation moves to the LLM.

- StepGame, MixFrame, HumanFrame, SpaceNLI: converted relations next to the unrotated ones.
- FoREST: EnFoR's record with the relation written twice, as read from the camera's and from the relatum's perspective,
  both in the camera's view.
- Route->Survey, RoomSpace, maze navigation: every facing is known, so every relation is converted (compass words, or
  screen moves for the maze).

``converter_prompt(column, X)`` and ``decide(column, text, x)`` mirror ``parser_prompt`` and ``decide`` of the task
modules. The prompts contain the conversion rule (a rotation table or a heading-tracking procedure) and, except on
MixFrame and HumanFrame, ask for the reasoning before the record.
"""

import json
import re

from enfor.solvers import directions, facings, frames, maze, room_grid, route, route_exact, spacenli
from enfor.tasks import COLUMNS, common, forest, mixframe, roomspace, route_survey, stepgame
from enfor.tasks import maze as maze_task
from enfor.tasks import spacenli as spacenli_task

MAX_TOKENS = 8192


def _edit(text, *edits):
    """``text`` with every (old, new) replacement applied; each old string must occur."""
    for old, new in edits:
        if old not in text:
            raise ValueError(f"prompt text not found: {old[:60]!r}")
        text = text.replace(old, new)
    return text


def _chat(shots):
    return [m for u, a in shots for m in ({"role": "user", "content": u}, {"role": "assistant", "content": a})]


def _record(text, marker="RECORD", required=False):
    """The JSON object after the last ``marker`` of a reply (anywhere in it if there is no marker, unless required)."""
    t = text or ""
    start = t.rfind(marker)
    if start < 0 and required:
        return None
    m = re.search(r"\{.*\}", t[max(start, 0) :], re.S)
    return json.loads(m.group(0)) if m else None


# ---------------------------------------------------------------------------------------------- StepGame
STEPGAME_SYSTEM = """You convert a spatial description into compass facts. Each agent faces a compass direction if stated, and positions are given from that agent's own point of view. You must rotate every position into compass terms.
Rotation table (what the agent's own words mean in compass terms):
- facing north: in front = north, behind = south, right = east, left = west
- facing east:  in front = east,  behind = west,  right = south, left = north
- facing south: in front = south, behind = north, right = west, left = east
- facing west:  in front = west,  behind = east,  right = north, left = south
Procedure: (1) list every agent's facing (a facing may be stated after other sentences about the same agent, and some facings may not be stated at all); (2) for every position sentence, name the reference agent, look up its facing, and rotate each word with the table; if the reference agent's facing is not stated, the sentence cannot be rotated: copy it unrotated as [A, [words], B] with the position words relative to B's own view (front, behind, left, right); (3) then output the facts: one fact per position sentence of the description and nothing else (no fact for the question and no derived facts); do not answer the question.
End with a line 'FACTS:' followed by a JSON list of [A, REL, B] meaning A is at REL of B, REL one of north, south, east, west, north_east, north_west, south_east, south_west, same_position, and a line 'UNROTATED:' followed by a JSON list of the unrotated statements.
Conventions: the agents stand on the cells of a grid. Each position statement moves exactly one cell in each direction it names, in the reference agent's own frame: 'A is in front of B' puts A one cell ahead of B, and 'A is behind B and on its left' puts A one cell back and one cell to the left of B. Two agents can share a cell (overlap). The answer is determined only if it is the same for every possible facing of every agent whose facing is not stated."""

STEPGAME_SHOTS = [
    (
        stepgame.PARSER_SHOT[0],
        """(1) Facings: Q east, U west; S not stated.
(2) "R is in front of Q and on its left": Q faces east, so in front = east, left = north -> R is north_east of Q.
"T is behind S": the facing of S is not stated -> keep it unrotated.
"V is on U's right": U faces west, so right = north -> V is north of U.
FACTS: [["R", "north_east", "Q"], ["V", "north", "U"]]
UNROTATED: [["T", ["behind"], "S"]]""",
    ),
    (
        "Every agent faces the compass direction stated for it, and a position given relative to an agent is seen from "
        "that agent's own point of view. Answers use compass directions: above is north and left is west. W faces "
        "north. X is behind W and on its right. Y is facing south. X is in front of Y, on its left. Z is turned "
        "towards the west. Z is behind Y.\n"
        "What is the relation of the agent Z to the agent W?",
        """(1) Facings: W north, Y south, Z west.
(2) "X is behind W and on its right": W faces north, so behind = south, right = east -> X is south_east of W.
"X is in front of Y, on its left": Y faces south, so in front = south, left = east -> X is south_east of Y.
"Z is behind Y": Y faces south, so behind = north -> Z is north of Y.
FACTS: [["X", "south_east", "W"], ["X", "south_east", "Y"], ["Z", "north", "Y"]]
UNROTATED: []""",
    ),
]


def _last_list(text, marker):
    """The JSON list after the last ``marker``; empty if the marker is missing."""
    i = text.rfind(marker)
    return json.JSONDecoder().raw_decode(text[text.index("[", i) :])[0] if i >= 0 else []


def _displacement(relation):
    """(dx, dy) of a compass relation, one cell per component it names; None if it names none."""
    r = str(relation).lower().replace("-", "_").replace(" ", "_")
    if r == "same_position":
        return 0, 0
    words = set(r.split("_"))
    dy = 1 if "north" in words else -1 if "south" in words else 0
    dx = 1 if "east" in words else -1 if "west" in words else 0
    return (dx, dy) if dx or dy else None


def _decide_stepgame(text, x):
    t = text or ""
    if "FACTS:" not in t:
        return None
    facts = [(str(a).lower(), str(b).lower(), _displacement(r)) for a, r, b in _last_list(t, "FACTS:")]
    unrotated = [(str(a).lower(), str(b).lower(), *facings._words(w)) for a, w, b in _last_list(t, "UNROTATED:")]
    a, b = re.search(r"agent (\w+) to the agent (\w+)", x["question"]).groups()
    facts = [(p, q, *d) for p, q, d in facts if d is not None]
    return facings.entailed_relation({}, unrotated, a.lower(), b.lower(), facts)


# ---------------------------------------------------------------------------------------------- FoREST
FOREST_SYSTEM = (
    "You convert one spatial scene description into the camera's view for a solver; you do not answer the question. "
    "Do not fill in what the text leaves open.\n"
    "Fields, in this order:\n"
    "- perspective: copy the words of the sentence giving the relation of the first object to the second which say "
    "whose perspective it is from, e.g. 'relative to the camera', 'relative to observer', 'from my perspective', 'from "
    "my point of view', 'relative to the car', 'from the car's perspective', 'at the car's own left side'; or '' if "
    "that sentence has no such words. Only that sentence counts: a sentence saying which way an object faces, and the "
    "question, never count.\n"
    "- frame: read off perspective only: 'camera' if it names the camera, observer, viewer, me or my, with or without "
    "'the' (e.g. 'relative to camera'); 'relatum' if it names the second object; 'unspecified' if perspective is ''. "
    "Never choose a frame from the direction word, the kind of object or the question.\n"
    "- facing: which way the second object faces, as written relative to the camera / observer: 'toward' (facing "
    "toward the camera), 'away', 'left', 'right', or 'none' if the text does not say.\n"
    "- camera_reading: the direction of the first object from the second object as seen by the camera if the relation "
    "is read from the camera's perspective: left, right, front (between the camera and the second object) or back "
    "(farther from the camera than the second object); this is the direction word as written.\n"
    "- object_reading: the direction of the first object from the second object as seen by the camera if the relation "
    "is read from the second object's own perspective: convert the word to the camera's view yourself with the "
    "rotation table (the object's own word -> the camera's word): facing toward the camera: front -> front, back -> "
    "back, left -> right, right -> left; facing away: front -> back, back -> front, left -> left, right -> right; "
    "facing left: front -> left, back -> right, left -> front, right -> back; facing right: front -> right, "
    "back -> left, left -> back, right -> front; null if the second object's facing is not stated.\n"
    "- view: whose perspective the question asks from: 'camera' (the camera, observer, viewer or me) or 'relatum' (the "
    "second object's perspective, view or angle). Words such as 'from the second object's position' only say where to "
    "measure from, not whose perspective.\n"
    "Give both readings whenever they exist, whatever the frame: the solver uses the frame to choose which readings "
    "count (camera: camera_reading; relatum: object_reading; unspecified: both). Reason step by step, then end with a "
    "line 'RECORD:' followed by the JSON object, e.g.\n"
    'RECORD: {"perspective": "", "frame": "unspecified", "facing": "right", "camera_reading": "left", '
    '"object_reading": "back", "view": "camera"}'
)

# (reasoning, camera reading, object reading) for the seven examples of EnFoR's parser prompt, in their order
FOREST_READINGS = [
    (
        "The relation sentence says 'relative to the car', so the frame is relatum. Camera reading: front. The car "
        "faces toward the camera, so its own front -> the camera's front.",
        "front",
        "front",
    ),
    (
        "The relation sentence has no perspective words, so the frame is unspecified. Camera reading: right. The sofa "
        "faces away, so its own right -> the camera's right.",
        "right",
        "right",
    ),
    (
        "The relation sentence says 'from the car's perspective', so the frame is relatum. Camera reading: left. The "
        "car faces right, so its own left -> the camera's back.",
        "left",
        "back",
    ),
    (
        "The relation sentence has no perspective words, so the frame is unspecified. Camera reading: front. The stove "
        "faces left, so its own front -> the camera's left.",
        "front",
        "left",
    ),
    (
        "The relation sentence says 'from the observer's perspective', so the frame is camera. Camera reading: right. "
        "The room's facing is not stated, so there is no object reading.",
        "right",
        None,
    ),
    (
        "The relation sentence has no perspective words, so the frame is unspecified. Camera reading: back. The "
        "barrel's facing is not stated, so there is no object reading.",
        "back",
        None,
    ),
    (
        "The relation sentence says 'from my perspective', so the frame is camera. Camera reading: left. The tablet "
        "faces right, so its own left -> the camera's back.",
        "left",
        "back",
    ),
]


def _forest_shots():
    parser = forest.parser_shots()
    out = []
    for i, (reasoning, camera, own) in enumerate(FOREST_READINGS):
        r = json.loads(parser[2 * i + 1]["content"])
        record = {k: r[k] for k in ("perspective", "frame", "facing")}
        record |= {"camera_reading": camera, "object_reading": own, "view": r["view"]}
        out.append((parser[2 * i]["content"], f"{reasoning}\nRECORD: {json.dumps(record)}"))
    return out


def _reading(word):
    w = str(word).lower().strip()
    return {"behind": "back", "in front": "front", "front of": "front"}.get(w, w)


def _decide_forest(column, text):
    r = _record(text, required=True)
    frame, facing, own = str(r.get("frame")).lower(), str(r.get("facing")).lower(), r.get("object_reading")
    facing = None if facing in ("none", "null", "", "unknown") else facing
    view = "camera" if str(r.get("view")).lower() in ("camera", "observer") else "relatum"
    readings = []
    if frame in ("camera", "unspecified"):
        readings.append(_reading(r.get("camera_reading")))
    if frame in ("relatum", "unspecified") and facing is not None and own not in (None, "", "null", "none"):
        readings.append(_reading(own))
    answers = sorted({frames.read(frames.REL_CAMERA[w], view, facing) for w in readings})
    if column == "forest_stated":
        return answers[0] if len(answers) == 1 else None
    return tuple(answers) or None


# ---------------------------------------------------------------------------------------------- Route->Survey
ROUTE_SYSTEM = _edit(
    route_survey.PARSER_SYSTEM,
    (
        "Do not answer the question and do not convert directions: copy every direction exactly as the text states it "
        "(left / right / ahead / behind in a route description, compass words in a survey description).",
        "Do not answer the question. Convert every direction into a compass word yourself (north, north-east, ...), "
        "using the facing at the start: turns become the compass direction you turn to, sides become the compass side, "
        "roads around a central place get their compass directions.",
    ),
    (
        "Reply with only the JSON object.",
        "Procedure: keep track of your heading as a compass direction. Start with the facing given. A left turn "
        "rotates the heading 90 degrees counter-clockwise (north -> west -> south -> east -> north), a right turn 90 "
        "degrees clockwise (north -> east -> south -> west -> north); going back along a road reverses the heading. A "
        "landmark on your left is on the side 90 degrees counter-clockwise from your heading, on your right 90 degrees "
        "clockwise. Write the heading after every turn in your reasoning, then end with a line 'RECORD:' followed by "
        "the JSON object.",
    ),
)
# route_rm uses a shorter record description and leaves out the survey example
ROUTE_RM_SYSTEM = _edit(
    ROUTE_SYSTEM,
    (
        ' (also when the direction is a compass word: "turn east back onto Oak Road" -> {"back_to": "Oak Road", '
        '"turn": "east"})',
        "",
    ),
    (
        ' (also "continue until you complete the tour and return to your starting point on <road>").\nWrite every '
        'sentence that names a side of the area ("The east is made up of X") as a boundary event, and fill '
        'start.facing from "Drive/Walk <compass> along <road>".',
        ".",
    ),
)


def _to_compass(record):
    """A parser example with every direction converted to a compass word along the traveler's heading."""
    word = lambda angle: route.EIGHT[round(angle / 45) % 8]  # noqa: E731
    heading, roads, events = route.COMPASS[record["start"]["facing"]], {}, []
    for e in record["events"]:
        e = dict(e)
        if "turn" in e:  # a turn back onto a road is stated for the reversed heading
            heading = route.absolute(e["turn"], (heading + 180) % 360 if "back_to" in e else heading)
            e["turn"] = word(heading)
        elif "side" in e:
            e["side"] = word(route.absolute(e["side"], heading))
        elif "hub" in e:
            roads = {r: route.absolute(d, heading) for r, d in e["roads"].items()}
            e["roads"] = {r: word(a) for r, a in roads.items()}
        elif "onto" in e:
            heading = roads[e["onto"]]
        events.append(e)
    return {**record, "events": events}


def _route_shots(column):
    shots = route_survey.SHOTS + ([] if column == "route_rm" else [route_survey.SURVEY_SHOT])
    out = []
    for user, record in shots:
        if not record["start"]["facing"]:  # the converter needs a facing at the start
            record = {**record, "start": {**record["start"], "facing": "north"}}
            user = user.replace("Question:\n", "Question:\n" + route_survey.facing_note("north"))
        out.append((user, "RECORD: " + json.dumps(_to_compass(record))))
    return out


# ---------------------------------------------------------------------------------------------- RoomSpace
ROOMSPACE_SYSTEM = (
    "You translate a room description into compass facts. The reader stands at a door looking inwards; convert every "
    "relation stated from that perspective into a compass direction yourself (north, south, east, west, north-east, "
    "north-west, south-east, south-west), so REL is a compass direction. "
    "Procedure: You stand at the door of the named wall looking inwards: at the southern door you face north, so in "
    "front of = north, behind = south, left = west, right = east; at the northern door you face south (in front of = "
    "south, left = east); at the western door you face east (in front of = east, left = north); at the eastern door "
    "you face west (in front of = west, left = south). Combined words combine (in front of and to the left of, from "
    "the southern door = north-west). Rotate every relation and the question with this table. Reason step by step, "
    "then end with a line 'RECORD:' followed by a JSON object:"
) + roomspace.SPEC_COMMON.removeprefix("Reply with only a JSON object:")

ROOMSPACE_SHOT = (
    f"{roomspace.EX_STORY}\nQuestion: {roomspace.EX_Q}",
    "I stand at the southern wall's door, so I face north: in front of = north, behind = south, left = west, right = "
    "east. 'the lamp is in front of and to the right of the desk' -> north-east. 'The bookshelf is behind the lamp' -> "
    "south. Question 'to the left of' -> west.\nRECORD: "
    + json.dumps(
        {
            "regions": [["desk", "north-west"], ["bookshelf", "east"]],
            "walls": [],
            "relations": [["lamp", "north-east", "desk", "short"], ["bookshelf", "south", "lamp", None]],
            "question": ["desk", "west", "bookshelf"],
        }
    ),
)


def _decide_roomspace(text):
    story, question = roomspace.to_text(_record(text, required=True), compass=True)
    return room_grid.answer(story, question) if question else None


# ---------------------------------------------------------------------------------------------- maze navigation
MAZE_SYSTEM = (
    "Rewrite the marked route as a list of moves in the absolute screen frame for a solver; do not answer. First "
    "reason step by step: go through the text sentence by sentence and convert each relation, then check every "
    "converted fact against the text. End with one line 'RECORD: ' followed by a JSON object "
    '{"moves": [...], "question": Q}: moves lists every step from S along the X cells to E as "up", "down", "left" or '
    '"right" (one entry per cell step). Q is {"kind": "right_turns"}, {"kind": "left_turns"} or {"kind": '
    '"total_turns"} for questions about the number of turns, or {"kind": "position", "relation": R} for \'Is the exit '
    "(E) <R> the starting point (S)?', with R copied as written.\n"
    "Conversion: write the coordinates (row, column) of S and of each X cell, follow the X cells from S to E one cell "
    "at a time, and name each step: row - 1 = up, row + 1 = down, column - 1 = left, column + 1 = right."
)
MAZE_TAIL = "Reason step by step, then end with the line 'RECORD: ' and the JSON record."
WORKED = "(step-by-step conversion of each sentence)\nRECORD: "  # placeholder for the reasoning of the examples
MAZE_SHOT = (
    f"{maze_task.PARSER_SHOT_USER}\n{MAZE_TAIL}",
    WORKED + json.dumps({"moves": ["right", "right", "down", "down", "right"], "question": {"kind": "right_turns"}}),
)


def _decide_maze(text, x):
    r = _record(text)
    question = r.get("question") or {}
    if question.get("kind") == "position" and not question.get("relation"):
        return None
    moves = [maze.MOVE[str(m).strip().lower()] for m in r["moves"]]
    return maze.maze_answer(moves, question, x["options"]) if moves else None


# ---------------------------------------------------------------------------------------------- SpaceNLI
SPACENLI_SYSTEM = _edit(
    spacenli_task.PARSER_SYSTEM,
    (
        "keep every direction in the frame it is stated in.",
        "keep every direction in the frame it is stated in, except that a direction may be converted to the compass "
        "(north_of / south_of / east_of / west_of) when the compass facing of the object whose front it refers to, or "
        "of the named viewer, is stated.",
    ),
    (
        "Reply with only a JSON object",
        "First reason step by step: go through each sentence, convert a direction to the compass only where the "
        "compass facing of its frame owner is stated (an object's own front is the direction it faces; behind is the "
        "opposite; left / right as seen by the viewer), copy every other direction in its stated frame, and check each "
        "atom against the text. End with one line 'RECORD: ' followed by a JSON object",
    ),
    (
        "  between (args [A, B, C]",
        "  north_of / south_of / east_of / west_of (args [A, B]: only for a direction converted from a stated compass "
        "facing),\n  between (args [A, B, C]",
    ),
)

# ---------------------------------------------------------------------------------------------- MixFrame, HumanFrame
MIXFRAME_SYSTEM = (
    "Transcribe the scene into a JSON record for a solver; do not answer the question. " + mixframe.CONV + "\n"
    "Reply with only a JSON object:\n"
    '{"facings": {person: "north" | "east" | "south" | "west" | {"same_as": person} | {"opposite_of": person} | null},\n'
    ' "relations": [[A, [words], B, frame]],\n'
    ' "question": {"target": person, "reference": person, "frame": "compass" | "own"}}\n'
    "List every person in facings as the text states it (null when it gives none). A person's facing is known if the "
    "text states it as a compass direction or says the person faces the same way as, or the opposite way from, a "
    "person whose facing is known. A relation [A, [words], B, frame] says where A is relative to B. Convert every "
    "relation into compass terms whenever you can: a relation seen from B's own facing, or from C's point of view, is "
    'rotated with that person\'s known facing and written with frame "compass" (words from north, south, east, '
    "west). Rotation: facing north, front = north, behind = south, right = east, left = west; facing east, front = "
    "east, behind = west, right = south, left = north; facing south, front = south, behind = north, right = west, "
    "left = east; facing west, front = west, behind = east, right = north, left = south. A relation whose frame "
    'owner\'s facing is not known cannot be rotated: copy it unrotated, with frame "own" (words from front, behind, '
    "left, right, seen from B's own facing) or {\"viewer\": C} (seen from C's point of view). For the question, frame "
    'is "compass" for a compass question and "own" for a question from the reference\'s own point of view.'
)
MIXFRAME_SHOT = (
    mixframe.PARSER_SHOT[0],
    {
        **mixframe.PARSER_SHOT[1],
        "relations": [
            ["Bo", ["east", "north"], "Ana", "compass"],
            ["Cy", ["south"], "Bo", "compass"],
            ["Dee", ["west"], "Ana", "compass"],
            ["Eli", ["right"], "Cy", {"viewer": "Dee"}],
        ],
    },
)


# ---------------------------------------------------------------------------------------------- all columns
def _family(column):
    return COLUMNS[column].__name__.rsplit(".", 1)[1]


def converter_prompt(column, X):
    """System prompt, examples and requests of the converter; the user text is the one of EnFoR's parser."""
    family = _family(column)
    requests = COLUMNS[column].parser_prompt(column, X)["requests"]
    if family == "stepgame":
        system, prefix = STEPGAME_SYSTEM, _chat(STEPGAME_SHOTS)
    elif family == "forest":
        system, prefix = FOREST_SYSTEM, _chat(_forest_shots())
    elif family == "route_survey":
        system, prefix = ROUTE_RM_SYSTEM if column == "route_rm" else ROUTE_SYSTEM, _chat(_route_shots(column))
    elif family == "roomspace":
        system, prefix = ROOMSPACE_SYSTEM, _chat([ROOMSPACE_SHOT])
    elif family == "maze":
        system, prefix = MAZE_SYSTEM, _chat([MAZE_SHOT])
        requests = [(key, user.replace(maze_task.TAIL, MAZE_TAIL)) for key, user in requests]
    elif family == "spacenli":
        system, prefix = SPACENLI_SYSTEM, _chat([(u, WORKED + json.dumps(r)) for u, r in spacenli_task.SHOTS])
    else:
        system, prefix = MIXFRAME_SYSTEM, _chat([(MIXFRAME_SHOT[0], json.dumps(MIXFRAME_SHOT[1]))])
        if column == "humanframe":
            system = mixframe.with_objects(system) + mixframe.FACES_PARSE
    return dict(system=system, prefix=prefix, requests=requests, effort="low", max_tokens=MAX_TOKENS)


def decide(column, text, x):
    """The solver's answer on a converted record; None when the record cannot be read, its relations are inconsistent or
    the solver leaves the question undecided."""
    family = _family(column)
    try:
        if family == "stepgame":
            return _decide_stepgame(text, x)
        if family == "forest":
            return _decide_forest(column, text)
        if family == "route_survey":
            return route_exact.answer_exact(_record(text), generic=True)
        if family == "roomspace":
            return _decide_roomspace(text)
        if family == "maze":
            return _decide_maze(text, x)
        if family == "spacenli":
            return spacenli.decide(_record(text, marker="RECORD:"))
        return directions.decide(common.last_object(text))
    except Exception:
        return None
