"""Exact entailment for scenes that mix compass, own-frame and other-viewer relations under the direction-only reading
(MixFrame, HumanFrame).

A parse lists each person's facing (a compass word, {"same_as": X}, {"opposite_of": X} or null) and relations
[A, words, B, frame]: A is at <words> from B, read in compass terms ("compass"), in B's own frame ("own") or in the
frame of a viewer C ({"viewer": C}). A relation word fixes only the direction of each component it names, at an
independent positive distance; a component it does not name is zero. Positions are reals and facings are variables
over the four compass directions. An answer is returned if the constraints entail it, else Unknown.
"""

from __future__ import annotations

import json
import re
from typing import Optional

UNKNOWN = "cannot be determined"
COMPASS = ["north", "east", "south", "west"]
# (forward, right) sign pattern -> answer, in compass terms (forward = north, right = east) or in the reference's frame
COMPASS_WORD = {
    (1, 0): "north",
    (-1, 0): "south",
    (0, 1): "east",
    (0, -1): "west",
    (1, 1): "north-east",
    (1, -1): "north-west",
    (-1, 1): "south-east",
    (-1, -1): "south-west",
    (0, 0): "same place",
}
OWN_WORD = {
    (1, 0): "front",
    (-1, 0): "behind",
    (0, 1): "right",
    (0, -1): "left",
    (1, 1): "front-right",
    (1, -1): "front-left",
    (-1, 1): "behind-right",
    (-1, -1): "behind-left",
    (0, 0): "same place",
}


def word_signs(words, frame):
    """(forward, right) signs of the relation words: north/south and east/west in compass terms, else
    front/behind and right/left."""
    s = " ".join(str(w).lower() for w in (words if isinstance(words, list) else [words]))
    if frame == "compass":
        f = 1 if "north" in s else -1 if "south" in s else 0
        r = 1 if "east" in s else -1 if "west" in s else 0
    else:
        f = 1 if ("front" in s or "ahead" in s) else -1 if ("behind" in s or "back" in s) else 0
        r = 1 if "right" in s else -1 if "left" in s else 0
    return f, r


def read_record(text):
    """(facings, relations, (target, reference, frame)) of a parse, lower-cased; relations are
    (locatum, relatum, kind, frame owner, signs) with the words of one (locatum, relatum, frame) merged; None if the
    parse cannot be read."""
    try:
        r = json.loads(re.search(r"\{.*\}", text or "", re.S).group(0))
        facings = {str(k).lower(): v for k, v in (r.get("facings") or {}).items()}
        merged = {}
        for a, ws, b, fr in r.get("relations") or []:
            a, b = str(a).lower(), str(b).lower()
            if isinstance(fr, dict):
                kind, owner = "viewer", str(fr.get("viewer")).lower()
            elif str(fr).lower() == "compass":
                kind, owner = "compass", None
            else:
                kind, owner = "own", b
            merged.setdefault((a, b, kind, owner), []).extend(ws if isinstance(ws, list) else [ws])
        relations = [(a, b, kind, o, word_signs(ws, kind)) for (a, b, kind, o), ws in merged.items()]
        q = r["question"]
        question = (str(q["target"]).lower(), str(q["reference"]).lower(), str(q.get("frame", "compass")).lower())
    except Exception:
        return None
    return facings, relations, question


def decide(text) -> Optional[str]:
    """The entailed answer, UNKNOWN, or None when the parse cannot be read or its constraints are inconsistent."""
    import z3

    rec = read_record(text)
    if rec is None:
        return None
    facings, relations, (t, ref, qframe) = rec
    names = set(facings) | {a for a, *_ in relations} | {b for _, b, *_ in relations}
    names |= {o for *_, o, _ in relations if o} | {t, ref}
    x = {a: z3.Real("x_" + a) for a in names}
    y = {a: z3.Real("y_" + a) for a in names}
    f = {a: z3.Int("f_" + a) for a in names}
    s = z3.Solver()
    for a in names:
        s.add(f[a] >= 0, f[a] <= 3)
    for a, v in facings.items():
        if isinstance(v, str) and v.lower() in COMPASS:
            s.add(f[a] == COMPASS.index(v.lower()))
        elif isinstance(v, dict) and v:
            tie, b = next(iter(v.items()))
            b = str(b).lower()
            if b in f:
                s.add(f[a] == f[b]) if "same" in tie else s.add(f[a] == (f[b] + 2) % 4)

    def heading(face):
        return z3.If(face == 1, 1, z3.If(face == 3, -1, 0)), z3.If(face == 0, 1, z3.If(face == 2, -1, 0))

    for i, (a, b, kind, owner, (sf, sr)) in enumerate(relations):
        p, q = z3.Real(f"p{i}"), z3.Real(f"q{i}")  # independent positive distances
        s.add(p > 0, q > 0)
        if kind == "compass":
            dx, dy = sr * q, sf * p
        else:
            hx, hy = heading(f[owner])
            dx, dy = sf * p * hx + sr * q * hy, sf * p * hy - sr * q * hx
        s.add(x[a] - x[b] == dx, y[a] - y[b] == dy)
    if s.check() != z3.sat:
        return None
    dx, dy = x[t] - x[ref], y[t] - y[ref]
    if qframe == "compass":
        fwd, right, words = dy, dx, COMPASS_WORD
    else:
        hx, hy = heading(f[ref])
        fwd, right, words = dx * hx + dy * hy, dx * hy - dy * hx, OWN_WORD
    sg = lambda v: z3.If(v > 0, 1, z3.If(v < 0, -1, 0))  # noqa: E731
    for (cf, cr), name in words.items():
        s.push()
        s.add(z3.Not(z3.And(sg(fwd) == cf, sg(right) == cr)))
        if s.check() == z3.unsat:
            return name
        s.pop()
    return UNKNOWN
