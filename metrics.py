"""Evaluation metrics (pure logic, no GUI).

Labels follow the project: +1 = Water (the "positive" class), -1 = Skip.
"""
from dataclasses import dataclass


def mse(y_true, y_pred):
    """Mean squared error: the average of (true - predicted)^2 over all samples.

    With labels and predictions in {-1, +1} every wrong answer costs (+-2)^2 = 4 and every
    right answer costs 0, so MSE = 4 * (share of wrong answers) = 4 * (1 - accuracy).
    """
    if not y_true:
        raise ValueError("MSE needs at least one sample.")
    return sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true)


@dataclass
class Confusion:
    """2x2 confusion matrix with Water as the positive class.

                          predicted Water   predicted Skip
        actual Water            tp                fn
        actual Skip             fp                tn
    """
    tp: int   # Water beds correctly sent to be watered
    fn: int   # Water beds wrongly skipped  (the plant stays thirsty)
    fp: int   # Skip beds wrongly watered   (wasted water)
    tn: int   # Skip beds correctly skipped

    @property
    def total(self):
        return self.tp + self.fn + self.fp + self.tn

    @property
    def accuracy(self):
        return (self.tp + self.tn) / self.total if self.total else 0.0

    @property
    def precision(self):
        """Of the beds predicted Water, how many really needed water."""
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def recall(self):
        """Of the beds that really needed water, how many the model caught."""
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def specificity(self):
        """Of the beds that really needed no water, how many the model left alone."""
        d = self.tn + self.fp
        return self.tn / d if d else 0.0

    @property
    def f1(self):
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def confusion_matrix(y_true, y_pred):
    tp = fn = fp = tn = 0
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            tp += 1
        elif t == 1:
            fn += 1
        elif p == 1:
            fp += 1
        else:
            tn += 1
    return Confusion(tp, fn, fp, tn)
