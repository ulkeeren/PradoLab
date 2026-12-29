"""Nonlinear shrinkage of a covariance matrix: Ledoit & Wolf's quadratic-inverse shrinkage, QIS (TG-112).

With few days for many instruments the largest eigenvalues of a sample covariance come out too large and the smallest too small, and a
minimum-variance portfolio puts its money exactly where they are too small. Linear shrinkage moves all of them by one share towards a
target; QIS gives each its own correction. Source: Ledoit & Wolf (2022), "Quadratic shrinkage for large covariance matrices", Bernoulli
28(3). Rewritten in numpy from the authors' code, github.com/pald22/covShrinkage, QIS.py, whose licence (BSD 2-clause) asks for this:

Copyright (c) 2021, Olivier Ledoit and Michael Wolf. All rights reserved.
Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are
met: 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
import numpy as np


def qis(x) -> np.ndarray:
    """[N x N] covariance of the returns `x` [days x N]; invertible also with fewer days than instruments."""
    x = np.asarray(x, float)
    n, p = len(x) - 1, x.shape[1]  # one day goes into the mean
    x = x - x.mean(axis=0)
    values, vectors = np.linalg.eigh(x.T @ x / n)
    values = values.clip(min=0)
    c = p / n
    h = min(c ** 2, 1 / c ** 2) ** 0.35 / p ** 0.35  # how far around an eigenvalue the others count
    inv = 1 / values[max(p - n, 0):]
    gap = inv[:, None] - inv
    near = gap ** 2 + (inv[:, None] * h) ** 2
    theta, conjugate = (inv[:, None] * gap / near).mean(axis=0), (inv[:, None] ** 2 * h / near).mean(axis=0)
    size = theta ** 2 + conjugate ** 2
    if p <= n:
        new = 1 / ((1 - c) ** 2 * inv + 2 * c * (1 - c) * inv * theta + c ** 2 * inv * size)
    else:
        new = np.r_[np.full(p - n, 1 / ((c - 1) * inv.mean())), 1 / (inv * size)]
    new *= values.sum() / new.sum()
    return (vectors * new) @ vectors.T
