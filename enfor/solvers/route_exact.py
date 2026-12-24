"""Exact route answers over the unstated distances (the generic exact check of the route reader).

``answer_exact(rec)`` returns the answer of a route parse if it holds for every feasible assignment of the n unstated
distances ("gaps") in the box [lo, hi]^n (default [1e-3, 50] in the description's distance unit), and raises
``Undecided`` when the answers differ, when a feasible assignment cannot be decided, or when none is feasible. With
``generic=True`` (the decision of the route columns) it ignores feasible sets of measure zero, such as a landmark
exactly at a junction; ``generic=False`` is the strict exact check. ``possible_answers(rec)`` returns the answers over
all feasible assignments.

Method. Headings never depend on the gaps, so every position coordinate is affine in the gaps with coefficients in
Q(sqrt 2) (headings are multiples of 45 degrees). The route reader ``enfor.solvers.route`` is loaded as a separate
module instance and run with:
  * ``vec`` returning exact Q(sqrt 2) unit vectors and stated distances read as exact decimals;
  * positions as affine forms (``Aff``) whose comparisons ask an oracle; the oracle enumerates the decision sequences
    by depth-first search (each path re-runs the simulation with a forced prefix) and checks every partial path
    condition with Z3 (linear real arithmetic over the box, with an auxiliary r, r * r = 2, r > 0, when a sqrt 2
    coefficient occurs);
  * tolerances: a constant 0 < |c| <= 1e-6 in a comparison or sum with a position is a positive infinitesimal, so the
    reader's float tolerances become exact strict or weak inequalities;
  * "from A to B" questions: the travel direction is that of pb - pa; when it lies on a fixed 45-degree line under the
    path condition, the heading is that line's direction or its opposite; a direction that varies with the gaps is
    handled without angles, as signs of polynomials of degree 2 decided by Z3 (nonlinear real arithmetic);
  * a path region has positive measure iff its strict interior (open box, weak inequalities made strict, no equality)
    is satisfiable.
"""

import importlib.util
import math
import time
from fractions import Fraction
from pathlib import Path

import z3

from enfor.solvers import Undecided

ROUTE_PY = Path(__file__).resolve().parent / "route.py"
TINY = 1e-6
Z3_TIMEOUT_MS = 20000  # per check; an unknown result counts as feasible (conservative)
TIME_CAP_S = 120  # per parse; exceeding it leaves the question undecided, like the path cap


class NonAxis(Exception):
    """A travel direction that varies continuously with the unstated distances (not handled exactly)."""


class NonLinear(Exception):
    """A product of two quantities that both depend on the unstated distances."""


# ---------------------------------------------------------------------------------------------- Q(sqrt 2) scalars
def num(x):
    """Exact rational for an int / float / Fraction (floats as their shortest decimal)."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, bool):
        return Fraction(int(x))
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError("non-finite number")
        return Fraction(repr(x))
    raise TypeError(type(x))


def is_tiny(x):
    return isinstance(x, float) and 0 < abs(x) <= TINY


class Q2:
    """a + b sqrt(2) with rational a, b."""

    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a, self.b = num(a), num(b)

    @staticmethod
    def of(x):
        return x if isinstance(x, Q2) else Q2(x)

    def __add__(self, o):
        if isinstance(o, Aff) or is_tiny(o):
            return Aff.const(self) + o
        if not isinstance(o, (Q2, int, float, Fraction)):
            return NotImplemented
        o = Q2.of(o)
        return Q2(self.a + o.a, self.b + o.b)

    __radd__ = __add__

    def __neg__(self):
        return Q2(-self.a, -self.b)

    def __sub__(self, o):
        if isinstance(o, Aff) or is_tiny(o):
            return Aff.const(self) - o
        if not isinstance(o, (Q2, int, float, Fraction)):
            return NotImplemented
        return self + (-Q2.of(o))

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, Aff):
            return o * self
        if not isinstance(o, (Q2, int, float, Fraction)):
            return NotImplemented
        o = Q2.of(o)
        return Q2(self.a * o.a + 2 * self.b * o.b, self.a * o.b + self.b * o.a)

    __rmul__ = __mul__

    def inv(self):
        d = self.a * self.a - 2 * self.b * self.b
        if d == 0:
            raise ZeroDivisionError("Q2 division by zero")
        return Q2(self.a / d, -self.b / d)

    def __truediv__(self, o):
        if isinstance(o, Aff):
            raise NonLinear("division by a position")
        return self * Q2.of(o).inv()

    def __rtruediv__(self, o):
        return Q2.of(o) * self.inv()

    def sign(self):
        a, b = self.a, self.b
        sa, sb = (a > 0) - (a < 0), (b > 0) - (b < 0)
        if sa == 0 or sb == 0 or sa == sb:
            return sa or sb
        return sa if a * a > 2 * b * b else sb  # a, b of opposite signs

    def __abs__(self):
        return -self if self.sign() < 0 else self

    def __float__(self):
        return float(self.a) + float(self.b) * math.sqrt(2)

    def __bool__(self):
        return not self.is_zero()

    def is_zero(self):
        return self.a == 0 and self.b == 0

    def key(self):
        return (self.a, self.b)

    def __eq__(self, o):
        if isinstance(o, Aff) or is_tiny(o):
            return Aff.const(self) == o
        if not isinstance(o, (Q2, int, float, Fraction)):
            return NotImplemented
        return (self - o).is_zero()

    def __hash__(self):
        return hash(self.key())

    def _cmp(self, o, op):
        return Aff.const(self)._cmp(o, op)

    def __lt__(self, o):
        return self._cmp(o, "<")

    def __le__(self, o):
        return self._cmp(o, "<=")

    def __gt__(self, o):
        return self._cmp(o, ">")

    def __ge__(self, o):
        return self._cmp(o, ">=")

    def __repr__(self):
        return f"Q2({self.a}+{self.b}r2)"


S2 = Q2(0, Fraction(1, 2))  # sqrt(2) / 2
_UNIT = [(Q2(0), Q2(1)), (S2, S2), (Q2(1), Q2(0)), (S2, -S2), (Q2(0), Q2(-1)), (-S2, -S2), (Q2(-1), Q2(0)), (-S2, S2)]


def vec(a):
    """Exact (east, north) unit vector of compass angle a (a multiple of 45 degrees)."""
    k = a / 45
    if abs(k - round(k)) > 1e-12:
        raise Undecided(f"heading {a} not a multiple of 45")
    return _UNIT[int(round(k)) % 8]


# ---------------------------------------------------------------------------------------------- affine forms
class Aff:
    """const + sum_i coef_i * g_i + eps * e, coefficients in Q(sqrt 2), eps a positive infinitesimal."""

    __slots__ = ("k", "c", "e")
    oracle = None  # set by Explorer.run

    def __init__(self, k=None, c=None, e=0):
        self.k = k if k is not None else Q2(0)
        self.c = c or {}
        self.e = Fraction(e)

    @staticmethod
    def const(x):
        if isinstance(x, Aff):
            return x
        if is_tiny(x):
            return Aff(e=1 if x > 0 else -1)
        return Aff(Q2.of(x))

    @staticmethod
    def var(i):
        return Aff(c={i: Q2(1)})

    def __add__(self, o):
        if not isinstance(o, (Aff, Q2, int, float, Fraction)):
            return NotImplemented
        o = Aff.const(o)
        c = dict(self.c)
        for i, v in o.c.items():
            s = c.get(i, Q2(0)) + v
            if s.is_zero():
                c.pop(i, None)
            else:
                c[i] = s
        return Aff(self.k + o.k, c, self.e + o.e)

    __radd__ = __add__

    def __neg__(self):
        return Aff(-self.k, {i: -v for i, v in self.c.items()}, -self.e)

    def __sub__(self, o):
        if not isinstance(o, (Aff, Q2, int, float, Fraction)):
            return NotImplemented
        return self + (-Aff.const(o))

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, Aff):
            if not o.c and o.e == 0:
                o = o.k
            elif not self.c and self.e == 0:
                return o * self.k
            else:
                raise NonLinear("product of two positions")
        if not isinstance(o, (Q2, int, float, Fraction)):
            return NotImplemented
        if is_tiny(o):
            raise NonLinear("tiny factor")
        q = Q2.of(o)
        if q.is_zero():
            return Aff()
        e = self.e * q.sign() if self.e else 0
        return Aff(self.k * q, {i: v * q for i, v in self.c.items()}, e)

    __rmul__ = __mul__

    def __truediv__(self, o):
        if isinstance(o, Aff):
            if o.c or o.e:
                raise NonLinear("division by a position")
            o = o.k
        return self * Q2.of(o).inv()

    def is_const(self):
        return not self.c

    # comparisons ------------------------------------------------------------------------------------------------
    def _cmp(self, o, op):
        if not isinstance(o, (Aff, Q2, int, float, Fraction)):
            return NotImplemented
        x = self - Aff.const(o)
        e = (x.e > 0) - (x.e < 0)
        S = {  # sign sets of the eps-free part L for which  L + e*eps  op  0
            0: {"<": {-1}, "<=": {-1, 0}, ">": {1}, ">=": {0, 1}, "==": {0}},
            1: {"<": {-1}, "<=": {-1}, ">": {0, 1}, ">=": {0, 1}, "==": set()},
            -1: {"<": {-1, 0}, "<=": {-1, 0}, ">": {1}, ">=": {1}, "==": set()},
        }[e][op]
        L = Aff(x.k, x.c)
        if not S:
            return False
        if S == {-1, 0, 1}:
            return True
        if L.is_const():
            return L.k.sign() in S
        return Aff.oracle.choose(L, [frozenset(S), frozenset({-1, 0, 1} - S)]) == 0

    def __lt__(self, o):
        return self._cmp(o, "<")

    def __le__(self, o):
        return self._cmp(o, "<=")

    def __gt__(self, o):
        return self._cmp(o, ">")

    def __ge__(self, o):
        return self._cmp(o, ">=")

    def __eq__(self, o):
        return self._cmp(o, "==")

    def __ne__(self, o):
        r = self._cmp(o, "==")
        return r if r is NotImplemented else not r

    __hash__ = object.__hash__

    def sign(self):
        """Sign of the form (eps breaks ties)."""
        L = Aff(self.k, self.c)
        if L.is_const():
            s = L.k.sign()
        else:
            s = [-1, 0, 1][Aff.oracle.choose(L, [frozenset({-1}), frozenset({0}), frozenset({1})])]
        if s == 0:
            s = (self.e > 0) - (self.e < 0)
        return s

    def __abs__(self):
        return -self if self.sign() < 0 else self

    def __bool__(self):
        return self.sign() != 0

    def __float__(self):
        raise NonLinear("float() of a position")

    def __repr__(self):
        return f"Aff({self.k}, {self.c}, eps={self.e})"


class Poly:
    """Polynomial in the gaps (monomial = sorted tuple of variable indices), for products of two positions."""

    __slots__ = ("t",)

    def __init__(self, t=None):
        self.t = {m: v for m, v in (t or {}).items() if not v.is_zero()}

    @staticmethod
    def of(x):
        if isinstance(x, Poly):
            return x
        if isinstance(x, Aff):
            if x.e:
                raise NonLinear("infinitesimal in a product")
            return Poly({(): x.k, **{(i,): v for i, v in x.c.items()}})
        return Poly({(): Q2.of(x)})

    def __add__(self, o):
        o = Poly.of(o)
        t = dict(self.t)
        for m, v in o.t.items():
            t[m] = t.get(m, Q2(0)) + v
        return Poly(t)

    def __neg__(self):
        return Poly({m: -v for m, v in self.t.items()})

    def __sub__(self, o):
        return self + (-Poly.of(o))

    def __mul__(self, o):
        o = Poly.of(o)
        t = {}
        for m1, v1 in self.t.items():
            for m2, v2 in o.t.items():
                m = tuple(sorted(m1 + m2))
                t[m] = t.get(m, Q2(0)) + v1 * v2
        return Poly(t)

    def terms(self):
        return sorted(self.t.items())

    def sign(self):
        if all(m == () for m in self.t):
            return self.t.get((), Q2(0)).sign()
        return [-1, 0, 1][Aff.oracle.choose(self, [frozenset({-1}), frozenset({0}), frozenset({1})])]


def terms(L):
    """Canonical (monomial, coefficient) list of an Aff or Poly."""
    if isinstance(L, Poly):
        return L.terms()
    return ([((), L.k)] if not L.k.is_zero() else []) + sorted(((i,), v) for i, v in L.c.items())


def P(x):
    return Poly.of(x)


class MathShim:
    """``math`` for the symbolic route reader: exact where positions are involved."""

    radians = staticmethod(math.radians)
    degrees = staticmethod(math.degrees)
    pi = math.pi

    @staticmethod
    def sin(x):
        return math.sin(x)

    @staticmethod
    def cos(x):
        return math.cos(x)

    @staticmethod
    def atan2(y, x):
        if isinstance(y, Aff) or isinstance(x, Aff):
            raise NonAxis("atan2 of a position difference")
        return math.atan2(float(y), float(x))

    @staticmethod
    def hypot(*a):
        if any(isinstance(v, Aff) for v in a):
            raise NonAxis("hypot of a position difference")
        return math.hypot(*map(float, a))

    @staticmethod
    def copysign(m, x):
        if isinstance(x, (Aff, Q2)):
            s = x.sign()
            return math.copysign(m, -1.0 if s < 0 else 1.0)
        return math.copysign(m, x)


# ---------------------------------------------------------------------------------------------- symbolic reader
def _load():
    spec = importlib.util.spec_from_file_location("enfor.solvers._route_symbolic", ROUTE_PY)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.vec = vec
    m.math = MathShim

    def move(self, d):
        if isinstance(d, (int, float)):
            d = Q2(num(d))  # a stated distance (float() in route.py) as its exact decimal
        v = m.vec(self.h)
        self.pos = (self.pos[0] + d * v[0], self.pos[1] + d * v[1])
        if self.road:
            self.roads[self.road]["pts"].append(self.pos)

    m.World.move = move
    m.route_where = _route_where_factory(m)
    return m


def _route_where_factory(m):
    def travel(pa, pb):
        """Heading of pb - pa when it lies on a fixed 45-degree line under the path condition; its length."""
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        for th in (0, 45, 90, 135):
            u = vec(th)
            cross = dx * u[1] - dy * u[0]
            if not isinstance(cross, Aff) or cross.is_const():
                if Aff.const(cross).sign() != 0:
                    continue
            elif not Aff.oracle.implied_zero(cross):
                continue
            t = dx * u[0] + dy * u[1]
            s = Aff.const(t).sign()
            if s == 0:
                raise Undecided("from = to")  # pb - pa is on this line and has zero length
            return (th if s > 0 else th + 180) % 360, (t if s > 0 else -t)
        return None

    def free_where(W, q, tgt, A, pa, pb):
        """route_where for a travel direction D = pb - pa that varies with the gaps: every test is the sign of a
        polynomial of degree <= 2 (axial coordinate (p - pa).D, lateral coordinate (p - o) x D; |D| > 0 cancels)."""
        D = (P(pb[0]) - P(pa[0]), P(pb[1]) - P(pa[1]))
        if D[0].sign() == 0 and D[1].sign() == 0:
            raise Undecided("from = to")
        road = W.pts[A]["road"]

        def lat(p, o):
            return (P(p[0]) - P(o[0])) * D[1] - (P(p[1]) - P(o[1])) * D[0]

        def ax(p, o):
            return (P(p[0]) - P(o[0])) * D[0] + (P(p[1]) - P(o[1])) * D[1]

        def along(u):  # D a positive multiple of the unit vector u (lateral(): |d - 90| < 1 degree taken as exact)
            return (D[0] * P(u[1]) - D[1] * P(u[0])).sign() == 0 and (D[0] * P(u[0]) + D[1] * P(u[1])).sign() > 0

        if W.kind(tgt) == "point" and W.pts[tgt]["road"] == road:
            sd = W.pts[tgt]["side"]
            side = "right" if along(vec(sd - 90)) else "left" if along(vec(sd + 90)) else None
        else:
            R = W.roads[road]
            sg = [lat(p, R["o"]).sign() for p in W.samples(tgt)]
            nz = [v for v in sg if v != 0]
            s = 1 if nz and all(v > 0 for v in nz) else -1 if nz and all(v < 0 for v in nz) else 0
            side = "right" if s > 0 else "left" if s < 0 else None
        if q.get("ask") == "side":
            if not side:
                raise Undecided("no side")
            return side
        if W.kind(tgt) == "road" and m._parallel_offset(W, tgt, road):
            if not side:
                raise Undecided("no side")
            return side
        S = W.samples(tgt)
        if all(ax(p, pa).sign() <= 0 for p in S):
            return "back"
        if all(ax(p, pb).sign() >= 0 for p in S):
            return "front"
        if not side:
            raise Undecided("no side")
        return side

    def route_where(W, q):
        """route.route_where with the from/to travel heading made exact (``travel``); otherwise unchanged."""
        tgt = W.name(q["target"])
        if q.get("from") is not None:
            A, B = W.name(q["from"]), W.name(q["to"])
            pa, pb = W.samples(A)[0], W.samples(B)[0]
            fixed = travel(pa, pb)
            if fixed is None:
                return free_where(W, q, tgt, A, pa, pb)
            h, length = fixed
            o = pa
            a, b = 0.0, length
            road = W.pts[A]["road"]
        else:
            road = W.name(q["along"])
            R = W.roads[road]
            ref = W.name(q["ref"])
            want = m.norm_dir(q.get("ref_pos"))
            h = None
            for s in (R["ax"], (R["ax"] + 180) % 360):
                if m.ref_position(W, ref, road, s) == want:
                    if h is not None:
                        raise Undecided("ambiguous travel direction")
                    h = s
            if h is None:
                raise Undecided("no travel direction fits")
            o = R["o"]
            span = [m._coords(p, o, h)[0] for p in R["pts"]]
            a, b = min(span), max(span)
        side = m.lateral(W, tgt, road, h)
        if q.get("ask") == "side":
            if not side:
                raise Undecided("no side")
            return side
        if W.kind(tgt) == "point" and W.pts[tgt]["road"] == road and q.get("from") is None:
            return side
        if W.kind(tgt) == "road" and m._parallel_offset(W, tgt, road):
            if not side:
                raise Undecided("no side")
            return side
        us = [m._coords(p, o, h)[0] for p in W.samples(tgt)]
        if max(us) <= a + m.TOL:
            return "back"
        if min(us) >= b - m.TOL:
            return "front"
        if not side:
            raise Undecided("no side")
        return side

    return route_where


RT = _load()


# ---------------------------------------------------------------------------------------------- oracle + DFS
class Explorer:
    def __init__(self, n, lo, hi, max_paths):
        self.n, self.max_paths = n, max_paths
        self.g = [z3.Real(f"g{i}") for i in range(n)]
        self.r = z3.Real("r2")
        lo, hi = z3.RealVal(str(num(lo))), z3.RealVal(str(num(hi)))
        self.box = [c for v in self.g for c in (v >= lo, v <= hi)]
        self.open_box = [c for v in self.g for c in (v > lo, v < hi)]
        self.capped = None

    # z3 terms
    def _q(self, q):
        t = z3.RealVal(str(q.a))
        if q.b != 0:
            t = t + z3.RealVal(str(q.b)) * self.r
        return t

    def _term(self, L):
        t = z3.RealVal(0)
        for mono, v in terms(L):
            x = self._q(v)
            for i in mono:
                x = x * self.g[i]
            t = t + x
        return t

    def _cons(self, L, S):
        t = self._term(L)
        S = set(S)
        if S == {-1}:
            return t < 0
        if S == {0}:
            return t == 0
        if S == {1}:
            return t > 0
        if S == {-1, 0}:
            return t <= 0
        if S == {0, 1}:
            return t >= 0
        if S == {-1, 1}:
            return z3.Or(t < 0, t > 0)
        raise ValueError(S)

    def _sat(self, c):
        self.solver.push()
        self.solver.add(c)
        r = self.solver.check()
        self.solver.pop()
        return r != z3.unsat

    @staticmethod
    def _key(L):
        """Normalized form (first coefficient positive) and the sign flip."""
        items = [(mo, v) for mo, v in terms(L) if mo != ()]
        flip = -1 if items and items[0][1].sign() < 0 else 1
        return tuple((mo, (v * flip).key()) for mo, v in terms(L)), flip

    def _add_fact(self, L, S):
        key, flip = self._key(L)
        S = {s * flip for s in S}
        self.known[key] = self.known.get(key, {-1, 0, 1}) & S

    def _possible(self, L):
        key, flip = self._key(L)
        return {s * flip for s in self.known.get(key, {-1, 0, 1})}

    def _assert(self, L, S):
        self._ensure_r(L)
        self.solver.add(self._cons(L, S))
        self._add_fact(L, S)
        self.trail.append((L, frozenset(S)))

    def _new_solver(self):
        s = z3.Solver()
        s.set("timeout", Z3_TIMEOUT_MS)
        return s

    def _interior(self):
        """Solver for the strict interior of the path region (open box, every weak inequality made strict); None if the
        region contains an equality."""
        s = self._new_solver()
        s.add(*self.open_box)
        if self.r_added:
            s.add(self.r * self.r == 2, self.r > 0)
        for L, S in self.trail:
            S = set(S) - {0}
            if not S:
                return None
            t = self._term(L)
            s.add({frozenset({-1}): t < 0, frozenset({1}): t > 0}.get(frozenset(S), z3.Or(t < 0, t > 0)))
        return s

    def _full_dim(self):
        """Whether the path region has positive measure (its strict interior is non-empty)."""
        s = self._interior()
        if s is None:
            return False
        return s.check() != z3.unsat

    def _ensure_r(self, L):
        if any(v.b != 0 for _, v in terms(L)) and not self.r_added:
            self.solver.add(self.r * self.r == 2, self.r > 0)
            self.r_added = True

    def choose(self, L, parts):
        """Index of the branch taken among sign-set parts of L (DFS over the feasible ones)."""
        poss = self._possible(L)
        live = [j for j, P in enumerate(parts) if P & poss]
        if self.depth < len(self.prefix):
            j = self.prefix[self.depth]
        else:
            if len(live) > 1:
                self._ensure_r(L)
                live = [j for j in live if self._sat(self._cons(L, parts[j] & poss))]
            if not live:
                raise RuntimeError("no feasible branch (inconsistent path condition)")
            j = live[0]
            for alt in live[1:]:
                self.pending.append(self.prefix_now + [alt])
        self.prefix_now.append(j)
        self.depth += 1
        P = parts[j] & poss
        if P != poss:
            self._assert(L, P)
        return j

    def implied_zero(self, L):
        """Whether L = 0 holds on the whole current path region (a check, not a branch)."""
        poss = self._possible(L)
        if poss == {0}:
            return True
        if 0 not in poss:
            return False
        self._ensure_r(L)
        return not self._sat(self._cons(L, poss - {0}))

    def run(self, fn):
        """Explore every path of fn(gap_forms); returns the leaves (kind, value, full-dimensional) and whether the path
        or time cap was hit."""
        self.pending = [[]]
        leaves = []
        t0 = time.time()
        while self.pending:
            if len(leaves) >= self.max_paths or time.time() - t0 > TIME_CAP_S:
                self.capped = "paths" if len(leaves) >= self.max_paths else "time"
                return leaves, True
            self.prefix = self.pending.pop()
            self.prefix_now, self.depth, self.known = [], 0, {}
            self.solver = self._new_solver()
            self.solver.add(*self.box)
            self.r_added = False
            self.trail = []
            Aff.oracle = self
            try:
                out = ("answer", fn([Aff.var(i) for i in range(self.n)]))
            except RT.Infeasible:
                out = ("infeasible", None)
            except NonAxis as e:
                out = ("nonaxis", str(e))
            except NonLinear as e:
                out = ("nonlinear", str(e))
            except Undecided as e:
                out = ("undecided", str(e)[:60])
            except Exception as e:  # noqa: BLE001 - any error makes the item undecided, as in route.answer
                out = ("error", f"{type(e).__name__}: {str(e)[:50]}")
            finally:
                Aff.oracle = None
            full = self._full_dim() if out[0] != "infeasible" else None
            leaves.append(out + (full,))
        return leaves, False


def n_gaps(rec):
    return sum(1 for e in rec.get("events") or [] if ("turn" in e and "onto" in e) or ("go" in e and e["go"] is None))


def _simulate(rec):
    def fn(gs):
        W = RT.World(rec, gs)
        q = rec["question"]
        return RT.survey_dir(W, q["target"], q["from"]) if q.get("ask") == "direction" else RT.route_where(W, q)

    return fn


def summarize(leaves, cap):
    """Outcome over the leaves: answers and failure kinds over all feasible paths, and over the full-dimensional ones
    (``generic``: assignments outside a measure-zero set)."""
    feas = [l for l in leaves if l[0] != "infeasible"]
    gen = [l for l in feas if l[2] is not False]

    def part(ls):
        kinds = {}
        for l in ls:
            if l[0] != "answer":
                kinds[l[0]] = kinds.get(l[0], 0) + 1
        return (
            sorted({l[1] for l in ls if l[0] == "answer"}),
            kinds,
            sorted({str(l[1])[:60] for l in ls if l[0] != "answer"})[:3],
        )

    answers, kinds, errors = part(feas)
    g_answers, g_kinds, _ = part(gen)
    return dict(
        answers=answers,
        kinds=kinds,
        errors=errors,
        generic_answers=g_answers,
        generic_kinds=g_kinds,
        cap=cap,
    )


def decision(o, generic=False):
    """The single answer of an outcome, or the reason it is undecided."""
    answers, kinds = (o["generic_answers"], o["generic_kinds"]) if generic else (o["answers"], o["kinds"])
    if o["cap"]:
        return None, "path cap"
    if kinds:
        return None, f"feasible assignment raises: {o['errors']}"
    if not answers:
        return None, "no feasible completion"
    if len(answers) > 1:
        return None, f"depends on unstated distances: {answers}"
    return answers[0], None


def possible_answers(rec, lo=1e-3, hi=50.0, max_paths=4000):
    """Outcome of the parse over all feasible gaps in [lo, hi]^n (see ``summarize``)."""
    if not isinstance(rec, dict):
        raise Undecided("no record")
    ex = Explorer(n_gaps(rec), lo, hi, max_paths)
    leaves, cap = ex.run(_simulate(rec))
    return summarize(leaves, cap)


def answer_exact(rec, lo=1e-3, hi=50.0, max_paths=4000, generic=False):
    """Answer that holds for every feasible assignment of the unstated distances in [lo, hi]^n (else Undecided);
    generic=True ignores feasible sets of measure zero."""
    answer, why = decision(possible_answers(rec, lo, hi, max_paths), generic)
    if answer is None:
        raise Undecided(why)
    return answer
