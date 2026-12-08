"""Part 2: simulated annealing for the watering route (pure logic, no GUI).

The robot starts at the dock (0, 0), visits every bed in `beds` exactly once, and returns to the dock.
"""
import math
import random
from dataclasses import dataclass, field

DOCK = (0.0, 0.0)

DEFAULTS = {"t0": 20.0, "cooling": 0.997, "seed": 42, "iterations": 5000}


@dataclass
class Bed:
    name: str
    x: float
    y: float
    moisture: float = 0.0
    temp: float = 0.0
    hours: float = 0.0


@dataclass
class AnnealResult:
    start_order: list                 # beds in the starting route
    best_order: list                  # beds in the best route found
    start_distance: float
    best_distance: float
    savings_m: float
    savings_pct: float
    current_history: list = field(default_factory=list)   # index = iteration, 0 = start
    best_history: list = field(default_factory=list)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def fmt_m(d):
    """28.0 -> '28', 30.25 -> '30.2' (at most one decimal, no trailing zero)."""
    return f"{d:.1f}".rstrip("0").rstrip(".")


def route_distance(order):
    """Dock -> beds in order -> dock, in metres."""
    pts = [DOCK] + [(b.x, b.y) for b in order] + [DOCK]
    return sum(dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def stops(order):
    """Names in visiting order, dock at both ends."""
    return ["Dock"] + [b.name for b in order] + ["Dock"]


def validate_settings(t0, cooling, seed, iterations):
    if not (t0 > 0):
        raise ValueError("Initial temperature must be greater than 0.")
    if not (0 < cooling < 1):
        raise ValueError("Cooling rate must be greater than 0 and less than 1.")
    if int(seed) != seed or seed < 0:
        raise ValueError("Random seed must be a nonnegative integer.")
    if int(iterations) != iterations or iterations < 1:
        raise ValueError("Iterations must be a positive integer.")


def anneal(beds, t0=20.0, cooling=0.997, seed=42, iterations=5000):
    """Simulated annealing over visiting orders.

    * Start: the beds in a random order drawn with `seed` (so the same seed gives the same run).
    * Move: 2-opt, i.e. reverse a random segment of the route.
    * Accept: always if shorter, otherwise with probability exp(-increase / T).
    * Cooling: T is multiplied by `cooling` after every iteration.
    * History: entry 0 is the starting distance for both lines; entry k is the state after iteration k.
    """
    validate_settings(t0, cooling, seed, iterations)
    rng = random.Random(seed)
    current = list(beds)
    rng.shuffle(current)
    cur_d = route_distance(current)
    start_order, start_d = list(current), cur_d
    best, best_d = list(current), cur_d
    cur_hist, best_hist = [cur_d], [best_d]

    n, T = len(current), float(t0)
    for _ in range(int(iterations)):
        if n >= 2:
            i, j = sorted(rng.sample(range(n), 2))
            cand = current[:i] + current[i:j + 1][::-1] + current[j + 1:]
            cand_d = route_distance(cand)
            delta = cand_d - cur_d
            if delta <= 0 or rng.random() < math.exp(-delta / max(T, 1e-12)):
                current, cur_d = cand, cand_d
                if cur_d < best_d:
                    best, best_d = list(current), cur_d
        T *= cooling
        cur_hist.append(cur_d)
        best_hist.append(best_d)

    saved = start_d - best_d
    pct = saved / start_d * 100 if start_d > 0 else 0.0
    return AnnealResult(start_order, best, start_d, best_d, saved, pct, cur_hist, best_hist)
