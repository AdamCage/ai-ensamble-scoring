"""Frozen paired-score arithmetic, used by the primary program and pack hooks."""

import json
import math


METRIC = "delta_log_loss"
SECONDARY = "delta_roc_auc"
EPSILON = 1e-6


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def metrics(rows):
    """Tie-aware Mann–Whitney AUC and the mean paired log-loss difference."""
    labels = [row[0] for row in rows]
    positives = sum(labels)
    negatives = len(rows) - positives
    losses, aucs = [], []
    for column in (1, 2):
        scores = [row[column] for row in rows]
        clipped = [min(1 - EPSILON, max(EPSILON, value)) for value in scores]
        losses.append(math.fsum(
            -math.log(p) if y else -math.log1p(-p) for y, p in zip(labels, clipped)
        ) / len(rows))
        from itertools import groupby
        twice_wins = negatives_seen = 0
        for _, group in groupby(sorted(zip(scores, labels)), key=lambda pair: pair[0]):
            tied = [y for _, y in group]
            positive_ties = sum(tied)
            negative_ties = len(tied) - positive_ties
            twice_wins += positive_ties * (2 * negatives_seen + negative_ties)
            negatives_seen += negative_ties
        aucs.append(twice_wins / (2 * positives * negatives))
    return {
        METRIC: losses[0] - losses[1], SECONDARY: aucs[0] - aucs[1],
        "candidate_log_loss": losses[0], "baseline_log_loss": losses[1],
        "candidate_roc_auc": aucs[0], "baseline_roc_auc": aucs[1],
        "rows": len(rows), "positives": positives,
    }


PRIMARY_SOURCE = r'''
import json
import math


METRIC = "delta_log_loss"
SECONDARY = "delta_roc_auc"
EPSILON = 1e-6


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def metrics(rows):
    """Tie-aware Mann–Whitney AUC and the mean paired log-loss difference."""
    labels = [row[0] for row in rows]
    positives = sum(labels)
    negatives = len(rows) - positives
    losses, aucs = [], []
    for column in (1, 2):
        scores = [row[column] for row in rows]
        clipped = [min(1 - EPSILON, max(EPSILON, value)) for value in scores]
        losses.append(math.fsum(
            -math.log(p) if y else -math.log1p(-p) for y, p in zip(labels, clipped)
        ) / len(rows))
        from itertools import groupby
        twice_wins = negatives_seen = 0
        for _, group in groupby(sorted(zip(scores, labels)), key=lambda pair: pair[0]):
            tied = [y for _, y in group]
            positive_ties = sum(tied)
            negative_ties = len(tied) - positive_ties
            twice_wins += positive_ties * (2 * negatives_seen + negative_ties)
            negatives_seen += negative_ties
        aucs.append(twice_wins / (2 * positives * negatives))
    return {
        METRIC: losses[0] - losses[1], SECONDARY: aucs[0] - aucs[1],
        "candidate_log_loss": losses[0], "baseline_log_loss": losses[1],
        "candidate_roc_auc": aucs[0], "baseline_roc_auc": aucs[1],
        "rows": len(rows), "positives": positives,
    }


'''

# Self-contained second program. Pair counts use search among negatives; the
# log-loss delta is computed per row before averaging.
SECOND_PASS = r"""
from bisect import bisect_left, bisect_right
import json
import math

def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def metrics(rows):
    positives = sum(row[0] for row in rows)
    def loss(y, score):
        p = max(1e-6, min(score, 1 - 1e-6))
        return -math.log(p) if y else -math.log1p(-p)
    def auc(column):
        negatives = sorted(row[column] for row in rows if row[0] == 0)
        twice_wins = sum(bisect_left(negatives, row[column]) +
                         bisect_right(negatives, row[column])
                         for row in rows if row[0])
        return twice_wins / (2 * len(negatives) * positives)
    a, b = auc(1), auc(2)
    ca = math.fsum(loss(y, p) for y, p, q in rows) / len(rows)
    cb = math.fsum(loss(y, q) for y, p, q in rows) / len(rows)
    return dict(delta_log_loss=math.fsum(loss(y, p) - loss(y, q) for y, p, q in rows) / len(rows),
                delta_roc_auc=a-b, candidate_log_loss=ca, baseline_log_loss=cb,
                candidate_roc_auc=a, baseline_roc_auc=b, rows=len(rows), positives=positives)
"""
