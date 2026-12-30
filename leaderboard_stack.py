"""Frozen decision stage for the Iteration 4 Kumo-L leaderboard submission."""
import csv
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

MEMBERS = ("k6", "inv2", "xgbra", "kumo_l")
GESTURES = ("rest", "fist", "open", "point", "pinch", "thumb-up")
REST, PINCH = 0, 4


def linear(features, weights, prefix):
    scaled = features.copy()
    scaled -= weights[f"{prefix}_mean"]
    scaled /= weights[f"{prefix}_scale"]
    return scaled @ weights[f"{prefix}_coef"].T + weights[f"{prefix}_bias"]


class LeaderboardStack:
    """Apply the exported stacker and rest/pinch resolver to member scores."""

    def __init__(self, root):
        with np.load(Path(root) / "stacker.npz", allow_pickle=False) as f:
            self.weights = dict(f)

    def predict_labels(self, probabilities):
        """Return class indices for an array of shape (queries, 4, 6)."""
        v = np.asarray(probabilities)
        if v.ndim != 3 or v.shape[1:] != (4, 6) or not np.isfinite(v).all():
            raise ValueError("Expected (queries, 4, 6) finite member probabilities")
        if (v < 0).any() or not np.allclose(v.sum(axis=-1), 1, atol=1e-5):
            raise ValueError("Each member must supply one probability distribution")
        x = np.log(np.clip(v.reshape(-1, 24), 1e-6, 1)).astype(np.float32)
        p = softmax(linear(x, self.weights, "stack"), axis=1)
        score = np.column_stack((np.log(p[:, REST] + 1e-6) - np.log(p[:, PINCH] + 1e-6),
                                 p[:, REST] + p[:, PINCH]))
        rest_probability = expit(linear(score, self.weights, "resolver").ravel())
        order = np.argsort(-p, axis=1)
        gate = np.isin(order[:, :2], [REST, PINCH]).all(axis=1)
        labels = p.argmax(axis=1)
        labels[gate] = np.where(rest_probability[gate] > self.weights["threshold"], REST, PINCH)
        return labels

    def predict(self, probabilities):
        if isinstance(probabilities, dict):
            probabilities = [probabilities[key] for key in MEMBERS]
        return GESTURES[int(self.predict_labels(np.asarray(probabilities)[None])[0])]

    def predict_folder(self, folder):
        """Use one CSV of four upstream member predictions per window."""
        files = sorted(path for path in Path(folder).glob("*.csv") if path.is_file())
        if not files:
            raise ValueError(f"No window probability CSVs found in {folder}")
        batches = []
        for path in files:
            with path.open(encoding="utf-8-sig", newline="") as file:
                rows = csv.DictReader(file)
                if not rows.fieldnames or not {"member", *GESTURES}.issubset(rows.fieldnames):
                    raise ValueError(f"{path.name} needs a member column and six gesture probability columns")
                members = {}
                for row in rows:
                    member = row["member"]
                    if member not in MEMBERS or member in members:
                        raise ValueError(f"{path.name} contains an unknown or duplicate member: {member!r}")
                    members[member] = [float(row[gesture]) for gesture in GESTURES]
                if members.keys() != set(MEMBERS):
                    raise ValueError(f"{path.name} must contain one row per leaderboard member")
                batches.append([members[member] for member in MEMBERS])
        labels = self.predict_labels(batches)
        return {path.name: GESTURES[label] for path, label in zip(files, labels)}
