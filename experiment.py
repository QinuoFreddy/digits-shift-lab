"""3-NN under single-pixel translations. Run from the repository root."""
import csv
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

MOVES = {"original": (0, 0), "left": (0, -1), "right": (0, 1),
         "up": (-1, 0), "down": (1, 0)}


def split_data():
    X, y = load_digits(return_X_y=True)
    pool, test, py, ty = train_test_split(
        X, y, test_size=.20, stratify=y, random_state=42)
    train, val, y_train, y_val = train_test_split(
        pool, py, test_size=.25, stratify=py, random_state=42)
    return (train, y_train), (val, y_val), (test, ty)


def shift(X, direction):
    """Move 8x8 pixels with zero padding. Positive offsets move down/right."""
    dy, dx = MOVES[direction]
    images = np.asarray(X).reshape(-1, 8, 8)
    out = np.zeros_like(images)
    h, w = 8 - abs(dy), 8 - abs(dx)
    y, x = max(0, dy), max(0, dx)
    out[:, y:y+h, x:x+w] = images[:, y-dy:y-dy+h, x-dx:x-dx+w]
    return out.reshape(-1, 64)


def augment(train, labels):
    # All copies stay on the training side of the split.
    return np.vstack([shift(train, d) for d in MOVES]), np.tile(labels, len(MOVES))


def predict(train, labels, queries, k=3):
    """Squared L2 distance in small batches. Ties use input order, then label."""
    if not 1 <= k <= len(train):
        raise ValueError("k must be between 1 and the training size")
    train = np.asarray(train, dtype=float)
    train_sq = np.sum(train ** 2, axis=1)
    predictions = []
    for start in range(0, len(queries), 64):
        batch = np.asarray(queries[start:start + 64], dtype=float)
        dist = train_sq + np.sum(batch ** 2, axis=1)[:, None] - 2 * batch @ train.T
        indices = np.argsort(dist, axis=1, kind="stable")[:, :k]
        for votes in labels[indices]:
            predictions.append(np.bincount(votes, minlength=10).argmax())
    return np.array(predictions)


def compare():
    (train, labels), (val, truth), _ = split_data()
    expanded, new_labels = augment(train, labels)
    rows = []
    for direction in MOVES:
        images = shift(val, direction)
        baseline = predict(train, labels, images) == truth
        augmented = predict(expanded, new_labels, images) == truth
        rows.append(dict(direction=direction, n=len(val),
                         original_train_correct=int(baseline.sum()),
                         augmented_train_correct=int(augmented.sum()),
                         fixed=int((~baseline & augmented).sum()),
                         regressed=int((baseline & ~augmented).sum())))
    return rows


def save_results(rows, folder="."):
    import matplotlib.pyplot as plt
    out = Path(folder)
    with (out / "results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(9, 4.55))
    fig.subplots_adjust(left=.08, bottom=.12, top=.72, right=.97)
    xs = np.arange(len(rows))
    for off, key, name, color in [(-.18, "original_train_correct", "Original training set", "#3A5D88"),
                                 (.18, "augmented_train_correct", "With translations", "#00877C")]:
        scores = [100 * r[key] / r["n"] for r in rows]
        bars = ax.bar(xs + off, scores, .33, color=color, label=name)
        ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=9, color="#203852")
    ax.set_xticks(xs, [r["direction"].title() for r in rows])
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E3E9EE")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors="#324861")
    fig.text(.055, .90, "Can training on shifted digits help?", fontsize=18,
             weight="bold", color="#172F49")
    fig.text(.055, .82, "3-NN accuracy (%)   /   360 validation images per condition",
             fontsize=10, color="#475F74")
    ax.legend(loc="lower right", bbox_to_anchor=(1.03, 1.10), ncol=2,
              frameon=False, fontsize=9, columnspacing=1)
    fig.savefig(out / "accuracy.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    records = compare()
    save_results(records)
    for row in records:
        print(row)
