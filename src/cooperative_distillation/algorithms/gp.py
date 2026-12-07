"""A small exact Gaussian process regressor, pure Python, no dependencies.

The experiment produces one observation per round.  After five rounds there
are five points.  That regime does not need (and cannot support) a heavy GP
library: an exact GP with a Matern 5/2 kernel and a hyperparameter grid
search over the log marginal likelihood is both sufficient and auditable.

Design constraints that shaped this file:

* ``n <= ~50`` observations, so an O(n^3) Cholesky per fit is free.
* Determinism: no randomness anywhere in fit or predict.
* Numerical safety over elegance: jitter escalation instead of failing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["GaussianProcess", "matern52", "cholesky", "cho_solve"]

_SQRT5 = math.sqrt(5.0)


def matern52(a: Sequence[float], b: Sequence[float],
             lengthscales: Sequence[float]) -> float:
    """Matern 5/2 correlation with per-dimension lengthscales.

    Matern 5/2 rather than the squared exponential because the response of a
    training run to its hyperparameters is not infinitely smooth; the RBF
    kernel would extrapolate far too confidently from four points.
    """
    total = 0.0
    for i in range(len(a)):
        ls = lengthscales[i] if i < len(lengthscales) else lengthscales[-1]
        if ls <= 0:
            ls = 1e-6
        d = (float(a[i]) - float(b[i])) / ls
        total += d * d
    r = math.sqrt(total)
    s = _SQRT5 * r
    return (1.0 + s + (5.0 / 3.0) * r * r) * math.exp(-s)


def cholesky(matrix: List[List[float]]) -> List[List[float]]:
    """Lower-triangular Cholesky factor.  Raises ValueError if not PD."""
    n = len(matrix)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = math.fsum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                val = matrix[i][i] - s
                if val <= 0.0:
                    raise ValueError("matrix is not positive definite")
                low[i][j] = math.sqrt(val)
            else:
                low[i][j] = (matrix[i][j] - s) / low[j][j]
    return low


def _forward_substitute(low: List[List[float]], rhs: Sequence[float]) -> List[float]:
    n = len(low)
    out = [0.0] * n
    for i in range(n):
        s = math.fsum(low[i][k] * out[k] for k in range(i))
        out[i] = (rhs[i] - s) / low[i][i]
    return out


def _backward_substitute(low: List[List[float]], rhs: Sequence[float]) -> List[float]:
    n = len(low)
    out = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = math.fsum(low[k][i] * out[k] for k in range(i + 1, n))
        out[i] = (rhs[i] - s) / low[i][i]
    return out


def cho_solve(low: List[List[float]], rhs: Sequence[float]) -> List[float]:
    return _backward_substitute(low, _forward_substitute(low, rhs))


@dataclass
class GaussianProcess:
    """Exact GP regression with a constant mean and grid-searched hyperparameters.

    Attributes set by :meth:`fit`:
        ``lengthscales``, ``signal_var``, ``noise_var``, ``log_marginal``.
    """

    dim: int
    lengthscale_grid: Sequence[float] = (0.15, 0.25, 0.4, 0.6, 0.9, 1.5)
    noise_grid: Sequence[float] = (0.0025, 0.01, 0.04, 0.1)
    jitter: float = 1e-8

    x_train: List[List[float]] = field(default_factory=list)
    y_train: List[float] = field(default_factory=list)
    lengthscales: List[float] = field(default_factory=list)
    signal_var: float = 1.0
    noise_var: float = 0.01
    log_marginal: float = float("-inf")
    _mean: float = 0.0
    _low: List[List[float]] = field(default_factory=list)
    _alpha: List[float] = field(default_factory=list)
    fitted: bool = False

    # ---------------------------------------------------------------- fitting

    def fit(self, x: Sequence[Sequence[float]], y: Sequence[float]) -> "GaussianProcess":
        self.x_train = [[float(v) for v in row] for row in x]
        self.y_train = [float(v) for v in y]
        n = len(self.x_train)
        self.fitted = False
        if n == 0:
            return self
        self._mean = math.fsum(self.y_train) / n
        centred = [v - self._mean for v in self.y_train]
        spread = math.fsum(v * v for v in centred) / max(1, n - 1) if n > 1 else 1.0
        signal_candidates = [max(1e-6, spread), max(1e-6, spread) * 3.0] if n > 1 else [1.0]

        best = None
        for ls in self.lengthscale_grid:
            for sv in signal_candidates:
                for nv in self.noise_grid:
                    try:
                        low, lml = self._factor([ls] * self.dim, sv, nv, centred)
                    except ValueError:
                        continue
                    if best is None or lml > best[0]:
                        best = (lml, [ls] * self.dim, sv, nv, low)
        if best is None:
            # last resort: heavy noise, unit signal
            low, lml = self._factor([0.5] * self.dim, 1.0, 0.25, centred)
            best = (lml, [0.5] * self.dim, 1.0, 0.25, low)
        self.log_marginal, self.lengthscales, self.signal_var, self.noise_var, self._low = best
        self._alpha = cho_solve(self._low, centred)
        self.fitted = True
        return self

    def _factor(self, lengthscales: Sequence[float], signal_var: float,
                noise_var: float, centred: Sequence[float]
                ) -> Tuple[List[List[float]], float]:
        n = len(self.x_train)
        jitter = self.jitter
        for _ in range(6):
            k = [[0.0] * n for _ in range(n)]
            for i in range(n):
                for j in range(i, n):
                    val = signal_var * matern52(self.x_train[i], self.x_train[j], lengthscales)
                    k[i][j] = val
                    k[j][i] = val
                k[i][i] += noise_var + jitter
            try:
                low = cholesky(k)
            except ValueError:
                jitter *= 100.0
                continue
            alpha = cho_solve(low, centred)
            fit_term = -0.5 * math.fsum(centred[i] * alpha[i] for i in range(n))
            det_term = -math.fsum(math.log(low[i][i]) for i in range(n))
            const = -0.5 * n * math.log(2.0 * math.pi)
            return low, fit_term + det_term + const
        raise ValueError("could not factor kernel matrix")

    # ------------------------------------------------------------- prediction

    def predict(self, x: Sequence[float]) -> Tuple[float, float]:
        """Return ``(mean, variance)`` of the predictive distribution."""
        if not self.fitted or not self.x_train:
            return (self._mean, self.signal_var + self.noise_var)
        ks = [self.signal_var * matern52(x, xi, self.lengthscales) for xi in self.x_train]
        mu = self._mean + math.fsum(ks[i] * self._alpha[i] for i in range(len(ks)))
        v = _forward_substitute(self._low, ks)
        var = self.signal_var - math.fsum(t * t for t in v)
        return (mu, max(1e-12, var))

    def predict_many(self, xs: Sequence[Sequence[float]]) -> List[Tuple[float, float]]:
        return [self.predict(x) for x in xs]

    def diagnostics(self) -> Dict[str, object]:
        return {
            "n_observations": len(self.x_train),
            "lengthscale": round(self.lengthscales[0], 4) if self.lengthscales else None,
            "signal_var": round(self.signal_var, 6),
            "noise_var": round(self.noise_var, 6),
            "log_marginal_likelihood": round(self.log_marginal, 4)
            if self.log_marginal != float("-inf") else None,
            "fitted": self.fitted,
        }

    def loo_rmse(self) -> Optional[float]:
        """Leave-one-out RMSE, refitting the factorisation each time.

        Cheap at this scale and the only honest way to tell whether the
        surrogate has learned anything at all yet.  Used to gate whether the
        proposal engine trusts the model or falls back to the ladder.
        """
        n = len(self.x_train)
        if n < 4:
            return None
        errors: List[float] = []
        for hold in range(n):
            xs = [self.x_train[i] for i in range(n) if i != hold]
            ys = [self.y_train[i] for i in range(n) if i != hold]
            sub = GaussianProcess(self.dim, self.lengthscale_grid, self.noise_grid,
                                  self.jitter)
            sub.fit(xs, ys)
            mu, _ = sub.predict(self.x_train[hold])
            errors.append((mu - self.y_train[hold]) ** 2)
        return math.sqrt(math.fsum(errors) / len(errors))
