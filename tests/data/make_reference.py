# SPDX-FileCopyrightText: Copyright (c) 2026 Hamidreza Keshavarz
# SPDX-License-Identifier: MIT
"""Write the models a NumPy implementation of SEFR gives for the test datasets.

The NumPy code is the reference the SEFR Arduino library is tested against. It
needs numpy, which the C tests do not:

    python tests/data/make_reference.py

reference.txt holds, for each dataset and stage, a line "name stage classes
features", then one line per class with its weights and its bias.
"""

import pathlib

import numpy as np

HERE = pathlib.Path(__file__).parent


def load(name):
    data = np.loadtxt(HERE / f"{name}.csv", delimiter=",")
    return data[:, 1:], data[:, 0].astype(int)


def sefr(x, y, k):
    n = np.bincount(y, minlength=k).astype(float)
    lo, hi = x.min(0), x.max(0)
    spread = hi - lo
    ok = spread > 0
    safe = np.where(ok, spread, 1)
    weights = np.zeros((k, x.shape[1]))
    biases = np.zeros(k)
    for c in range(k):
        mean_pos = np.where(ok, (x[y == c].mean(0) - lo) / safe, 0)
        mean_neg = np.where(ok, (x[y != c].mean(0) - lo) / safe, 0)
        w = np.where(ok, (mean_pos - mean_neg) / (mean_pos + mean_neg + 1e-7), 0)
        threshold = ((len(y) - n[c]) * (w @ mean_pos) + n[c] * (w @ mean_neg)) / len(y)
        weights[c] = np.where(ok, w / safe, 0)
        biases[c] = -(threshold + weights[c] @ lo)
    return weights, biases


def lda(x, y, k, weights, biases):
    scores = x @ weights.T + biases
    means = np.array([scores[y == c].mean(0) for c in range(k)])
    residual = scores - means[y]
    cov = residual.T @ residual / len(y)
    cov += (1e-6 * np.trace(cov) / k + 1e-12) * np.eye(k)
    coef = np.linalg.solve(cov, means.T).T
    prior = np.log(np.bincount(y, minlength=k) / len(y))
    new_biases = prior + coef @ biases - 0.5 * np.einsum("ck,ck->c", coef, means)
    return coef @ weights, new_biases


def main():
    lines = []
    for name in ("iris", "wine", "cancer"):
        x, y = load(name)
        k = int(y.max()) + 1
        plain = sefr(x, y, k)
        refined = lda(x, y, k, *plain)
        for stage, (weights, biases) in (("plain", plain), ("refined", refined)):
            lines.append(f"{name} {stage} {k} {x.shape[1]}")
            for c in range(k):
                lines.append(" ".join(repr(float(v)) for v in [*weights[c], biases[c]]))
    (HERE / "reference.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
