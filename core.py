"""Shared app logic. NO GUI code here, so any front-end (plain or styled) can use it."""
import os
import random
from dataclasses import dataclass, field

from perceptron import Perceptron, load_csv, RANGES
from metrics import mse, confusion_matrix, Confusion
from annealing import Bed, AnnealResult, anneal, validate_settings

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(HERE, "greenhouse_train.csv")
TEST_PATH = os.path.join(HERE, "greenhouse_test.csv")

# ---------------- Part 1 ----------------
FEATURES = [  # (key, label, unit, lo, hi, default)
    ("moisture", "Soil moisture", "%", *RANGES["soil_moisture_pct"], 32),
    ("temp", "Air temperature", "°C", *RANGES["air_temperature_c"], 28),
    ("hours", "Hours since watering", "h", *RANGES["hours_since_watering"], 48),
]

PRESETS = {
    "Dry & Hot": (20, 38, 90),
    "Recently Watered": (60, 25, 5),
    "Mild Afternoon": (45, 27, 30),
}


def train_size():
    """Number of labelled samples in the training CSV."""
    with open(TRAIN_PATH, encoding="utf-8") as f:
        return max(0, sum(1 for line in f if line.strip()) - 1)


class NotTrainedError(Exception):
    pass


@dataclass
class TrainResult:
    train_acc: float
    test_acc: float
    weights: list
    bias: float
    epochs: int = 0                 # passes over the training data
    best_epoch: int = 0             # epoch whose weights were kept
    train_mse: float = 0.0
    test_mse: float = 0.0
    train_confusion: Confusion = None
    test_confusion: Confusion = None
    history: list = field(default_factory=list)   # per-epoch train MSE / accuracy
    init_seed: int = None           # seed of the random start, None = started from zero weights


# ---------------- Part 2 ----------------
SETTING_FIELDS = [  # (key, label, hint, default text)
    ("t0", "Initial temperature", "greater than 0", "20"),
    ("cooling", "Cooling rate", "between 0 and 1", "0.997"),
    ("seed", "Random seed", "integer, 0 or more", "42"),
    ("iterations", "Iterations", "integer, 1 or more", "5000"),
]

# name, x (m), y (m), moisture %, temperature °C, hours since watering.
# Same four beds as the PDF example: A, B, C need water, D is skipped.
EXAMPLE_BEDS = [
    ("A", "6", "0", "20", "30", "80"),
    ("B", "6", "8", "25", "33", "95"),
    ("C", "0", "8", "30", "28", "100"),
    ("D", "4", "4", "60", "25", "10"),
]


@dataclass
class PlanResult:
    beds: list            # every bed (Water and Skip)
    labels: dict          # bed name -> "Water" / "Skip"
    water: list
    skip: list
    anneal: AnnealResult
    settings: dict


def _number(text, label, integer=False):
    t = str(text).strip()
    if not t:
        raise ValueError(f"{label} is required.")
    try:
        v = float(t)
    except ValueError:
        raise ValueError(f"{label} must be a number.") from None
    if integer:
        if v != int(v):
            raise ValueError(f"{label} must be a whole number.")
        v = int(v)
    return v


def parse_settings(raw):
    """raw: dict of strings with keys t0, cooling, seed, iterations -> validated numbers."""
    s = {
        "t0": _number(raw["t0"], "Initial temperature"),
        "cooling": _number(raw["cooling"], "Cooling rate"),
        "seed": _number(raw["seed"], "Random seed", integer=True),
        "iterations": _number(raw["iterations"], "Iterations", integer=True),
    }
    validate_settings(**s)
    return s


def parse_beds(rows):
    """rows: list of 6 strings (name, x, y, moisture, temp, hours) -> list[Bed]. Raises ValueError."""
    if not rows:
        raise ValueError("Add at least one bed.")
    beds, seen = [], set()
    for i, row in enumerate(rows, 1):
        name = str(row[0]).strip()
        if not name:
            raise ValueError(f"Bed in row {i} needs a name.")
        if name.lower() in seen:
            raise ValueError(f"Bed name '{name}' is used twice.")
        seen.add(name.lower())
        x = _number(row[1], f"Bed {name}: x")
        y = _number(row[2], f"Bed {name}: y")
        reads = []
        for text, (_k, label, unit, lo, hi, _d) in zip(row[3:6], FEATURES):
            v = _number(text, f"Bed {name}: {label.lower()}")
            if not lo <= v <= hi:
                raise ValueError(f"Bed {name}: {label.lower()} must be between {lo} and {hi}.")
            reads.append(v)
        beds.append(Bed(name, x, y, *reads))
    return beds


def next_bed_name(existing):
    """A, B, C ... then B27, B28 ... skipping names already used."""
    used = {n.strip().lower() for n in existing}
    for i in range(26):
        if chr(65 + i).lower() not in used:
            return chr(65 + i)
    k = 27
    while f"b{k}" in used:
        k += 1
    return f"B{k}"


def random_bed_rows(n=10, seed=42):
    """Reproducible random beds for demos (same row format as EXAMPLE_BEDS)."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        rows.append((chr(65 + i) if i < 26 else f"B{i + 1}",
                     str(rng.randint(1, 12)), str(rng.randint(1, 12)),
                     f"{rng.uniform(13, 70):.1f}", f"{rng.uniform(15, 40):.1f}",
                     f"{rng.uniform(1, 107):.1f}"))
    return rows


class Session:
    """Holds the model and exposes the actions every UI needs."""

    def __init__(self):
        self.model = Perceptron()
        self.trained = False

    def has_default_test_file(self):
        return os.path.exists(TEST_PATH)

    def train_and_test(self, test_path=None, random_start=False):
        """Train on the train CSV only, then evaluate on the test CSV."""
        Xtr, ytr = load_csv(TRAIN_PATH)
        Xte, yte = load_csv(test_path or TEST_PATH)
        self.model = Perceptron()
        # a fresh seed on every call, so each press starts from a different point;
        # the seed is reported so a run can be repeated
        init_seed = random.SystemRandom().randrange(1_000_000) if random_start else None
        train_acc = self.model.train(Xtr, ytr, init_seed=init_seed)
        test_acc = self.model.accuracy(Xte, yte)
        self.trained = True
        pred_tr, pred_te = self.model.predict_all(Xtr), self.model.predict_all(Xte)
        return TrainResult(
            train_acc, test_acc, list(self.model.w), self.model.b,
            epochs=self.model.epochs_run, best_epoch=self.model.best_epoch,
            train_mse=mse(ytr, pred_tr), test_mse=mse(yte, pred_te),
            train_confusion=confusion_matrix(ytr, pred_tr),
            test_confusion=confusion_matrix(yte, pred_te),
            history=list(self.model.history), init_seed=init_seed)

    def predict(self, moisture, temp, hours):
        """Returns 'Water' or 'Skip'. Raises ValueError on out-of-range input."""
        if not self.trained:
            raise NotTrainedError("Click Train and Test first.")
        return self.model.predict(moisture, temp, hours)

    def plan(self, bed_rows, setting_texts):
        """Part 2: classify every bed with the trained perceptron, then anneal a route through
        the Water beds. Raises NotTrainedError / ValueError with a message fit to show the user."""
        if not self.trained:
            raise NotTrainedError("Train the model on the Perceptron tab first.")
        settings = parse_settings(setting_texts)
        beds = parse_beds(bed_rows)
        labels = {b.name: self.model.predict(b.moisture, b.temp, b.hours) for b in beds}
        water = [b for b in beds if labels[b.name] == "Water"]
        skip = [b for b in beds if labels[b.name] == "Skip"]
        return PlanResult(beds, labels, water, skip, anneal(water, **settings), settings)
