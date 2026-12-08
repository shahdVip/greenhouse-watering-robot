"""Part 1: Perceptron for the Greenhouse Watering Robot (core logic, no GUI)."""
import csv
import random

from metrics import mse as _mse

RANGES = {
    "soil_moisture_pct": (0, 100),
    "air_temperature_c": (10, 45),
    "hours_since_watering": (0, 120),
}


def scale(moisture, temp, hours):
    """Required scaling. Used for training AND every prediction."""
    return [moisture / 100.0, (temp - 10.0) / 35.0, hours / 120.0]


def load_csv(path):
    X, y = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            X.append(scale(float(row["soil_moisture_pct"]),
                           float(row["air_temperature_c"]),
                           float(row["hours_since_watering"])))
            y.append(int(row["water_label"]))
    return X, y


class Perceptron:
    def __init__(self):
        self.w = [0.0, 0.0, 0.0]
        self.b = 0.0
        self.epochs_run = 0       # how many passes over the training data were made
        self.best_epoch = 0       # the epoch whose weights were kept (0 = the starting weights)
        self.history = []         # one record per epoch: epoch, errors, mse, accuracy (TRAIN only)

    def predict_scaled(self, x):
        s = self.b + sum(wi * xi for wi, xi in zip(self.w, x))
        return 1 if s >= 0 else -1          # tie goes to Water

    def predict_all(self, X):
        """+1 / -1 for every already-scaled row."""
        return [self.predict_scaled(x) for x in X]

    def accuracy(self, X, y):
        return sum(self.predict_scaled(x) == t for x, t in zip(X, y)) / len(y)

    def train(self, X, y, epochs=200, lr=0.1, seed=42, init_seed=None):
        """Perceptron rule + 'pocket': keep the weights with the best TRAIN accuracy.
        The test set is never used here.

        One epoch = one full pass over the training rows in a freshly shuffled order. After every
        epoch we record the training MSE and accuracy in `self.history` (epoch 0 = start).

        init_seed=None  -> start from all-zero weights (the default, fully repeatable).
        init_seed=<int> -> start from small random weights and bias in [-0.5, 0.5], drawn from
                           that seed. The row shuffling still uses `seed`."""
        if init_seed is not None:
            r0 = random.Random(init_seed)
            self.w = [r0.uniform(-0.5, 0.5) for _ in range(3)]
            self.b = r0.uniform(-0.5, 0.5)
        else:
            self.w, self.b = [0.0, 0.0, 0.0], 0.0
        rng = random.Random(seed)
        idx = list(range(len(X)))
        start_acc = self.accuracy(X, y)
        best = (start_acc, self.w[:], self.b)
        self.epochs_run, self.best_epoch = 0, 0
        self.history = [{"epoch": 0, "errors": None, "mse": _mse(y, self.predict_all(X)),
                         "accuracy": start_acc}]
        for _ in range(epochs):
            self.epochs_run += 1
            rng.shuffle(idx)
            errors = 0
            for i in idx:
                if self.predict_scaled(X[i]) != y[i]:
                    for k in range(3):
                        self.w[k] += lr * y[i] * X[i][k]
                    self.b += lr * y[i]
                    errors += 1
            preds = self.predict_all(X)
            acc = sum(p == t for p, t in zip(preds, y)) / len(y)
            self.history.append({"epoch": self.epochs_run, "errors": errors,
                                 "mse": _mse(y, preds), "accuracy": acc})
            if acc > best[0]:
                best = (acc, self.w[:], self.b)
                self.best_epoch = self.epochs_run
            if errors == 0:                  # perfectly separated -> stop
                break
        _, self.w, self.b = best
        return best[0]

    def predict(self, moisture, temp, hours):
        """Raw readings in, 'Water' / 'Skip' out. Validates ranges."""
        for name, v in zip(RANGES, (moisture, temp, hours)):
            lo, hi = RANGES[name]
            if not (lo <= v <= hi):
                raise ValueError(f"{name} must be between {lo} and {hi}")
        return "Water" if self.predict_scaled(scale(moisture, temp, hours)) == 1 else "Skip"


if __name__ == "__main__":
    import sys
    X, y = load_csv(sys.argv[1] if len(sys.argv) > 1 else "greenhouse_train.csv")
    p = Perceptron()
    print("train accuracy:", p.train(X, y))
    print("weights:", p.w, "bias:", p.b)
    print(p.predict(20, 25, 90), p.predict(60, 25, 5))
