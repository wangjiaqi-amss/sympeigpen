"""
SympEigPen -- exact quadratic penalty method for the symplectic eigenvalue problem.

Author: Jiaqi Wang (LSEC, AMSS), Nachuan Xiao (SDS, CUHK-SZ), Xin Liu (LSEC, AMSS)

Single-file, self-contained implementation of every numerical experiment in
"Exact Quadratic Penalty Function for Symplectic Eigenvalue Problem"
(COAP-D-26-00763):

  * beta-scan    Tables 3--5  (penalty parameter sweep)
  * ablation     Tables 7--8  (penalty-update policy; GD vs SympEigPen-B)
  * application  Table 9      (lowest normal modes of spring--mass lattices)
  * convergence  Figures 1--3 (subspace error vs elapsed time)
  * scaling      Table 6      (timing / error / residue vs matrix size)

Dependencies: numpy, scipy, matplotlib (Python >= 3.10).

Examples
--------
    python3 sympeigpen.py beta-scan          # Tables 3-5
    python3 sympeigpen.py ablation           # Tables 7-8
    python3 sympeigpen.py application        # Table 9
    python3 sympeigpen.py convergence        # Figures 1-3
    python3 sympeigpen.py scaling            # Table 6
    python3 sympeigpen.py all --quick        # smoke test, tiny sizes
    python3 sympeigpen.py demo --family dense --n 100 --p 5
"""

import argparse
import csv
import json
import os
import sys
import time
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh, eigs, splu
from scipy.linalg import cho_factor, cho_solve, schur, eigh
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# ===================== sympeigpen/config.py =====================


from dataclasses import asdict, dataclass




#: Multipliers of ``d_p`` used in the penalty scan of Section 4.1.
PENALTY_MULTIPLIERS = (1.0001, None, 2.0, 5.0, 10.0, 100.0)  # None -> beta_sug


@dataclass
class Settings:
    """Solver settings shared by all experiments.

    Defaults are the values listed in Section 4 of the paper:
    ``gamma_init = 1e-4``, ``gamma in [1e-8, 1e5]``, ``xi in [0.99, 1]``,
    ``delta_eps = 0.1``, ``eps_0 = 0.1``, ``delta = 0.5``, ``lambda = 1e-8``,
    ``L = 50``, ``eta = 1.1``, penalty-gradient target ``eps = 1e-7``.
    """

    tol: float = 1e-7
    delta: float = 0.5
    lam: float = 1e-8
    memory: int = 50
    gamma_init: float = 1e-4
    gamma_lo: float = 1e-8
    gamma_hi: float = 1e5
    xi_lo: float = 0.99
    xi_hi: float = 1.0
    eta: float = 1.1
    stage_tol0: float = 0.1
    stage_decay: float = 0.1
    #: Riemannian baseline (Section 3.4)
    rho: float = 0.5
    rm_step_rule: str = "manopt"      # "manopt" (paper timings) or "bb"
    rm_line_search: str = "zh"        # "zh" with manopt, "gll" with bb
    rm_zh_beta: float = 1e-4
    rm_zh_delta: float = 0.1
    rm_zh_alpha: float = 0.85
    rm_gamma_init: float = 1.0
    rm_gamma_lo: float = 1e-8
    rm_gamma_hi: float = 1e5
    rm_tol: float = 1e-6
    rm_ftol: float = 1e-12
    rm_max_iter: int = 50_000
    #: common budget
    max_iter: int = 200_000
    time_limit: float = 3600.0
    seed: int = 42
    beta_floor: bool = False

    def bb_kwargs(self) -> dict:
        """Keyword arguments of :func:`sympeigpen.solvers.bb.sympeigpen_b`."""
        return dict(
            delta=self.delta,
            lam=self.lam,
            memory=self.memory,
            gamma_init=self.gamma_init,
            gamma_lo=self.gamma_lo,
            gamma_hi=self.gamma_hi,
            max_iter=self.max_iter,
        )

    def algo2_kwargs(self) -> dict:
        """Keyword arguments of :func:`sympeigpen.solvers.bb.sympeigpen`."""
        kwargs = self.bb_kwargs()
        kwargs.update(
            eta=self.eta,
            stage_tol0=self.stage_tol0,
            stage_decay=self.stage_decay,
            xi_bounds=(self.xi_lo, self.xi_hi),
        )
        return kwargs

    def gd_kwargs(self) -> dict:
        return dict(
            delta=self.delta,
            lam=self.lam,
            gamma_init=self.gamma_init,
            gamma_hi=self.gamma_hi,
            max_iter=self.max_iter,
        )

    def rm_kwargs(self) -> dict:
        return dict(
            rho=self.rho,
            step_rule=self.rm_step_rule,
            line_search=self.rm_line_search,
            zh_beta=self.rm_zh_beta,
            zh_delta=self.rm_zh_delta,
            zh_alpha=self.rm_zh_alpha,
            gamma_init=self.rm_gamma_init,
            gamma_lo=self.rm_gamma_lo,
            gamma_hi=self.rm_gamma_hi,
            tol=self.rm_tol,
            ftol=self.rm_ftol,
            delta=self.delta,
            lam=self.lam,
            memory=self.memory,
            max_iter=self.rm_max_iter,
        )

    def as_dict(self) -> dict:
        return asdict(self)


# ===================== sympeigpen/symplectic.py =====================


import numpy as np
from scipy.linalg import schur




def symplectic_matrix(k: int) -> np.ndarray:
    """Return the ``2k x 2k`` matrix ``J_k = [[0, I], [-I, 0]]``."""
    return np.block(
        [[np.zeros((k, k), dtype=float), np.eye(k)], [-np.eye(k), np.zeros((k, k), dtype=float)]]
    )


def apply_J(X: np.ndarray) -> np.ndarray:
    """Return ``J_n @ X`` without forming ``J_n``.

    For ``X`` with ``2n`` rows this is ``[X[n:]; -X[:n]]``; it costs only
    memory traffic, which is why every solver uses it instead of a matmul.
    """
    if X.shape[0] % 2:
        raise ValueError("X must have an even number of rows")
    n = X.shape[0] // 2
    return np.concatenate((X[n:], -X[:n]), axis=0)


def sym(M: np.ndarray) -> np.ndarray:
    """Symmetric part of ``M``."""
    return 0.5 * (M + M.T)


def skew(M: np.ndarray) -> np.ndarray:
    """Skew-symmetric part of ``M``."""
    return 0.5 * (M - M.T)


def symplectic_gram(X: np.ndarray) -> np.ndarray:
    """Return ``X.T @ J_n @ X`` (skew-symmetric by construction)."""
    return skew(X.T @ apply_J(X))


def is_symplectic(X: np.ndarray, p: int | None = None, tol: float = 1e-8) -> bool:
    """Check ``X.T @ J_n @ X == J_p`` up to ``tol`` (Frobenius norm)."""
    if p is None:
        p = X.shape[1] // 2
    residual = symplectic_gram(X) - symplectic_matrix(p)
    return bool(np.linalg.norm(residual, "fro") <= tol)


def symplectic_basis_indices(n: int, p: int) -> np.ndarray:
    """Column indices of ``[I_p, 0; 0, I_p]`` inside the ``2n x 2n`` identity.

    ``I[:, idx]`` is the initial iterate used in the numerical experiments
    (columns ``1..p`` and ``n+1..n+p``).
    """
    return np.concatenate((np.arange(p), np.arange(n, n + p)))


def symplectic_svd(X: np.ndarray, *, tol: float = 1e-12):
    """Symplectic singular value decomposition (SSVD) of ``X``.

    For ``X in R^{2n x 2p}`` with ``det(X.T @ J_n @ X) != 0`` there are
    ``S in Sp(2p, 2n)``, ``sigma > 0`` and orthogonal ``T`` with

        X = S diag(sigma, sigma) T.T ,   i.e.  S.T @ J_n @ S = J_p.

    This is the construction of Lemma 2 of the paper: the real Schur form of
    the skew matrix ``X.T @ J_n @ X`` is block diagonal with ``2 x 2`` blocks
    ``[[0, mu_j], [-mu_j, 0]]``; scaling the corresponding columns of
    ``X @ Q`` by ``1 / sqrt(mu_j)`` makes them symplectic.

    Returns
    -------
    S : (2n, 2p) ndarray
        Symplectic factor.
    sigma : (p,) ndarray
        Singular values in increasing order.
    T : (2p, 2p) ndarray
        Orthogonal factor.
    """
    n2, k2 = X.shape
    if n2 % 2 or k2 % 2:
        raise ValueError("X must have even dimensions")
    if k2 > n2:
        raise ValueError("X must have at least as many rows as columns")
    p = k2 // 2

    K = X.T @ apply_J(X)
    K = skew(K)
    if np.linalg.norm(K, "fro") <= tol:
        raise ValueError("symplectic SVD requires det(X.T J_n X) != 0")

    T, Q = schur(K, output="real")

    # The Schur form of a skew matrix is block diagonal with 2x2 blocks
    # [[0, mu], [-mu, 0]].  Orient each block so that mu > 0.
    blocks = []
    for j in range(p):
        mu = float(T[2 * j, 2 * j + 1])
        if abs(float(T[2 * j, 2 * j])) > 1e-8 or abs(float(T[2 * j + 1, 2 * j + 1])) > 1e-8:
            raise ValueError("symplectic SVD failed: Schur form is not block diagonal")
        if mu < 0.0:
            Q = Q.copy()
            Q[:, 2 * j + 1] *= -1.0
            mu = -mu
        if mu <= tol:
            raise ValueError("symplectic SVD failed: zero singular value")
        blocks.append((mu, j))
    blocks.sort(key=lambda t: t[0])

    # Perfect shuffle: column j holds the first vector of block j, column
    # p + j the second one, so that the pair (j, p + j) is matched.
    Qs = np.empty((k2, k2))
    sigma = np.empty(p)
    for k, (mu, j) in enumerate(blocks):
        Qs[:, k] = Q[:, 2 * j]
        Qs[:, p + k] = Q[:, 2 * j + 1]
        sigma[k] = np.sqrt(mu)
    S = (X @ Qs) * np.concatenate((1.0 / sigma, 1.0 / sigma))

    # Numerical safeguard: enforce S.T @ J_n @ S = J_p exactly in the pairs.
    gram = S.T @ apply_J(S)
    for j in range(p):
        if gram[j, p + j] < 0.0:
            S[:, [j, p + j]] = S[:, [p + j, j]]
            gram = S.T @ apply_J(S)
    return S, sigma, Qs


def williamson(A: np.ndarray, *, tol: float = 1e-10):
    """Williamson diagonal form of an SPD matrix.

    Returns ``d`` (increasing symplectic eigenvalues) and ``S`` with
    ``S.T @ A @ S = diag(d, d)`` and ``S.T @ J_n @ S = J_n``.

    Parameters
    ----------
    A : (2n, 2n) ndarray
        Symmetric positive definite matrix.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] % 2:
        raise ValueError("A must be a square matrix of even dimension")
    n2 = A.shape[0]
    n = n2 // 2

    # Eigenvalues of J_n A are +-i d_j; the eigenvector for +i d_j is u + i w
    # with A u = d J_n w and A w = -d J_n u.
    lam, vecs = np.linalg.eig(apply_J(A))
    scale = max(1.0, np.abs(lam).max())
    pos = np.flatnonzero(lam.imag > tol * scale)
    if pos.size != n:
        raise ValueError("unexpected spectrum of J_n A (is A positive definite?)")
    order = pos[np.argsort(lam[pos].imag)]
    d = lam[order].imag

    S = np.empty((n2, 2 * n))
    for j, idx in enumerate(order):
        v = vecs[:, idx]
        u, w = v.real, v.imag
        pairing = u @ apply_J(w)
        if abs(pairing) < tol:
            raise ValueError("degenerate symplectic eigenvector")
        u = u / np.sqrt(abs(pairing))
        w = w / np.sqrt(abs(pairing)) * np.sign(pairing)
        S[:, j] = u
        S[:, n + j] = w
    return d, S


def srr(X: np.ndarray, matvec, p: int | None = None):
    """Symplectic Rayleigh--Ritz (SRR) recovery.

    Given ``X`` with ``det(X.T J_n X) != 0``, compute
    ``(S_fin, D_fin) = SRR(X)`` with ``S_fin in Sp(2p, 2n)`` and
    ``S_fin.T @ A @ S_fin = diag(D_fin, D_fin)``.

    Parameters
    ----------
    X : (2n, 2p) ndarray
        Approximate solution.
    matvec : callable
        ``matvec(X) -> A @ X``.
    p : int, optional
        Number of pairs (default ``X.shape[1] // 2``).
    """
    if p is None:
        p = X.shape[1] // 2
    S, _, _ = symplectic_svd(X)
    B = S.T @ matvec(S)
    B = sym(B)
    d, U = williamson(B)
    return S @ U, np.concatenate((d, d))


# ===================== sympeigpen/metrics.py =====================


import numpy as np





def _projector(X: np.ndarray) -> np.ndarray:
    """Orthogonal projector onto ``range(X)``."""
    Q, _ = np.linalg.qr(X)
    return Q @ Q.T


def subspace_error(X: np.ndarray, X_ref: np.ndarray) -> float:
    """Golub--Werman subspace error ``||P_X - P_ref||_F``."""
    return float(np.linalg.norm(_projector(X) - _projector(X_ref), "fro"))


def residue(X: np.ndarray, D: np.ndarray, matvec) -> float:
    """Relative residual ``||A X - J_n X J_p^T diag(D, D)||_F / ||A X||_F``.

    ``X`` is the symplectic basis returned by the final SRR recovery and
    ``D`` the vector of Ritz values (length ``2p``).
    """
    p = X.shape[1] // 2
    Jp = symplectic_matrix(p)
    block = np.diag(np.asarray(D, dtype=float))
    AX = matvec(X)
    residual = AX - apply_J(X @ Jp.T @ block)
    denom = np.linalg.norm(AX, "fro")
    return float(np.linalg.norm(residual, "fro") / (denom if denom > 0 else 1.0))


def relative_eigenvalue_error(D: np.ndarray, d_ref: np.ndarray) -> float:
    """``max_j |d_hat_j - d_j| / d_j`` over the ``p`` target pairs."""
    D = np.asarray(D, dtype=float)
    p = D.size // 2
    d_hat = D[:p]
    d_ref = np.asarray(d_ref, dtype=float)[:p]
    return float(np.max(np.abs(d_hat - d_ref) / d_ref))


def ritz_values(S_fin: np.ndarray, matvec, p: int | None = None):
    """Ritz values of ``A`` in ``range(S_fin)``.

    Returns ``(d, S_fin)` where ``d`` holds the ``p`` values with
    ``S_fin.T @ A @ S_fin = diag(d, d)``.  Only used for moderate ``p``.
    """

    if p is None:
        p = S_fin.shape[1] // 2
    B = S_fin.T @ matvec(S_fin)
    B = 0.5 * (B + B.T)
    d, U = williamson(B)
    return d, S_fin @ U


def reference_basis(A: np.ndarray, p: int, *, matvec=None):
    """Reference eigenspace and symplectic eigenvalues for a dense SPD ``A``.

    Uses the direct Williamson decomposition (Lemma 2 / Section 2) for
    matrices of moderate size.
    """

    d, S = williamson(A)
    X_ref = S[:, symplectic_basis_indices(S.shape[0] // 2, p)]
    return X_ref, d[:p]


# ===================== sympeigpen/penalty.py =====================


from dataclasses import dataclass

import numpy as np





@dataclass
class Counters:
    """Work counters reported in the tables of the paper."""

    matvecs: int = 0  # products of A with a 2p-column block
    f_evals: int = 0  # evaluations of f_beta
    g_evals: int = 0  # evaluations of grad f_beta
    iters: int = 0  # accepted updates
    srr: int = 0  # internal SRR restarts

    def as_dict(self) -> dict:
        return {
            "matvecs": self.matvecs,
            "f_evals": self.f_evals,
            "g_evals": self.g_evals,
            "iters": self.iters,
            "srr": self.srr,
        }


class TPM:
    """Objective, gradient and Hessian-vector product of the penalty model."""

    def __init__(self, matvec, n: int, p: int, beta: float, counters: Counters | None = None):
        if beta <= 0:
            raise ValueError("beta must be positive")
        self.n = n
        self.p = p
        self.beta = float(beta)
        self._matvec = matvec
        self.counters = Counters() if counters is None else counters
        self._Jp = symplectic_matrix(p)

    @property
    def Jp(self) -> np.ndarray:
        """The block matrix ``J_p``."""
        return self._Jp

    # -- basic pieces -------------------------------------------------------

    def gram(self, X: np.ndarray) -> np.ndarray:
        """Return ``X.T J_n X - J_p``."""
        return X.T @ apply_J(X) - self._Jp

    def ax(self, X: np.ndarray) -> np.ndarray:
        """Return ``A X``, counting one product with ``A``."""
        self.counters.matvecs += 1
        return self._matvec(X)

    # -- objective and gradient --------------------------------------------

    def f_ax(self, X: np.ndarray):
        """Objective value together with ``A X`` (one matvec)."""
        self.counters.f_evals += 1
        AX = self.ax(X)
        G = X.T @ apply_J(X) - self._Jp
        fval = 0.5 * float(np.sum(X * AX)) + 0.25 * self.beta * float(np.sum(G * G))
        return fval, AX

    def grad_from(self, X: np.ndarray, AX: np.ndarray) -> np.ndarray:
        """Gradient given ``A X`` (no matvec)."""
        self.counters.g_evals += 1
        return AX - self.beta * apply_J(X @ (X.T @ apply_J(X) - self._Jp))

    def f(self, X: np.ndarray) -> float:
        """Objective value (one matvec)."""
        return self.f_ax(X)[0]

    def grad(self, X: np.ndarray) -> np.ndarray:
        """Gradient (one matvec)."""
        return self.grad_from(X, self.ax(X))

    def fg(self, X: np.ndarray):
        """Objective, gradient and ``A X`` sharing a single matvec."""
        fval, AX = self.f_ax(X)
        return fval, self.grad_from(X, AX), AX

    # -- second order -------------------------------------------------------

    def hvp(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Hessian-vector product ``nabla^2 f_beta(X)[Y]``."""
        G = self.gram(X)
        H = X.T @ apply_J(Y) + Y.T @ apply_J(X)
        return self.ax(Y) - self.beta * (apply_J(Y @ G) + apply_J(X @ H))

    def hess_quad(self, X: np.ndarray, Y: np.ndarray) -> float:
        """Quadratic form ``<Y, nabla^2 f_beta(X) Y>`` (eq. (6))."""
        G = self.gram(X)
        YJY = Y.T @ apply_J(Y)
        H = X.T @ apply_J(Y) + Y.T @ apply_J(X)
        # tr(YJY * G) = -sum(YJY * G) because G is skew-symmetric.
        return (
            float(np.sum(Y * self.ax(Y)))
            + self.beta * float(np.sum(YJY * G))
            + 0.5 * self.beta * float(np.sum(H * H))
        )


# ===================== sympeigpen/solvers/common.py =====================


import time
from dataclasses import dataclass, field

import numpy as np




class LineSearchFailure(RuntimeError):
    """Raised when the backtracking line search exceeds its trial budget."""


@dataclass
class SolverResult:
    """Outcome of one solver run."""

    method: str
    X: np.ndarray
    fval: float
    gnorm: float
    iters: int
    status: str
    seconds: float = 0.0
    counters: dict = field(default_factory=dict)
    history: list = field(default_factory=list)  # [(seconds, X), ...]
    extra: dict = field(default_factory=dict)


class SnapshotRecorder:
    """Keep a bounded, uniform-in-index sample of the iterates.

    Convergence plots need the subspace error against elapsed time, but
    storing every iterate is prohibitive for large ``n``.  The recorder
    appends the iterate whenever the running index reaches the current
    stride; once the buffer is full it keeps every second snapshot and
    doubles the stride.  The cost is ``O(max_snapshots)`` matrices and the
    sample always covers the whole run.
    """

    def __init__(self, max_snapshots: int = 40):
        self.max_snapshots = max(2, int(max_snapshots))
        self.history: list[tuple[float, np.ndarray]] = []
        self._next = 0
        self._stride = 1

    def maybe_append(self, it: int, X: np.ndarray, elapsed: float) -> None:
        if it < self._next:
            return
        self.force_append(X, elapsed)
        self._next = it + self._stride

    def force_append(self, X: np.ndarray, elapsed: float) -> None:
        """Append one snapshot unconditionally (e.g. a restart point)."""
        if len(self.history) >= 2 * self.max_snapshots:
            self.history[:] = self.history[::2]
            self._stride *= 2
        self.history.append((float(elapsed), X.copy()))


class Timer:
    """Wall-clock solve time, excluding convergence-checkpoint bookkeeping."""

    def __init__(self):
        self._t0 = time.perf_counter()
        self._recording_seconds = 0.0

    def __call__(self) -> float:
        return time.perf_counter() - self._t0 - self._recording_seconds

    def checkpoint(self, recorder: SnapshotRecorder, X: np.ndarray, it: int | None = None):
        started = time.perf_counter()
        elapsed = started - self._t0 - self._recording_seconds
        try:
            if it is None:
                recorder.force_append(X, elapsed)
            else:
                recorder.maybe_append(it, X, elapsed)
        finally:
            self._recording_seconds += time.perf_counter() - started


def gll_search(fun, X: np.ndarray, G: np.ndarray, gamma: float, window_max: float,
               *, delta: float, lam: float, max_trials: int = 100):
    """Grippo--Lampariello--Lucidi backtracking.

    ``fun(Y)`` must return ``(f(Y), payload)`` where ``payload`` is passed
    back unchanged (the penalty model returns ``A @ Y`` there, so that the
    accepted trial does not need a second matvec).

    Returns ``(s, f_new, payload, t)`` for the first
    ``s = delta**t * gamma`` satisfying

        f(X - s G) <= window_max - lam * s * ||G||_F^2 .
    """
    g2 = float(np.sum(G * G))
    if g2 == 0.0:
        raise ValueError("zero gradient in line search")
    s = gamma
    f_trial, payload = fun(X - s * G)
    t = 0
    while f_trial > window_max - lam * s * g2:
        t += 1
        if t > max_trials:
            raise LineSearchFailure(f"line search exceeded {max_trials} trials")
        s *= delta
        f_trial, payload = fun(X - s * G)
    return s, f_trial, payload, t


# ===================== sympeigpen/solvers/bb.py =====================


import numpy as np





# ---------------------------------------------------------------------------
# Barzilai--Borwein step size (eq. (8) of the paper)
# ---------------------------------------------------------------------------


def bb_step(k: int, S_prev, Z_prev, gamma_init: float) -> float:
    """Alternating BB1/BB2 trial step.

    ``S_prev = X^(k) - X^(k-1)`` and ``Z_prev = grad f(X^(k)) - grad f(X^(k-1))``.
    The quotient is accepted only when it is *valid*: the denominator is
    strictly positive and the quotient is finite and nonnegative; otherwise
    the initial step is returned.
    """
    if k == 0 or S_prev is None:
        return gamma_init
    ssz = float(np.sum(S_prev * Z_prev))
    sss = float(np.sum(S_prev * S_prev))
    zzz = float(np.sum(Z_prev * Z_prev))
    if k % 2 == 0:  # BB1
        denom = abs(ssz)
        if denom > 0.0 and np.isfinite(denom):
            gamma = sss / denom
            if np.isfinite(gamma) and gamma >= 0.0:
                return float(gamma)
    else:  # BB2
        if zzz > 0.0 and np.isfinite(zzz):
            gamma = abs(ssz) / zzz
            if np.isfinite(gamma) and gamma >= 0.0:
                return float(gamma)
    return gamma_init


def _clip(gamma: float, lo: float, hi: float) -> float:
    return float(min(hi, max(lo, gamma)))


# ---------------------------------------------------------------------------
# Algorithm 1
# ---------------------------------------------------------------------------


def sympeigpen_b(
    problem,
    X0: np.ndarray,
    beta: float,
    *,
    tol: float = 1e-7,
    delta: float = 0.5,
    lam: float = 1e-8,
    memory: int = 50,
    gamma_init: float = 1e-4,
    gamma_lo: float = 1e-8,
    gamma_hi: float = 1e5,
    max_iter: int = 200_000,
    counters: Counters | None = None,
    recorder: SnapshotRecorder | None = None,
    clock: Timer | None = None,
    stage_tol: float | None = None,
    rng: np.random.Generator | None = None,
    xi_bounds: tuple[float, float] | None = None,
) -> SolverResult:
    """Algorithm 1 of the paper (``SympEigPen-B``).

    Parameters
    ----------
    problem : Problem
        Supplies ``matvec``.
    X0 : (2n, 2p) ndarray
        Initial iterate with ``det(X0.T J X0) != 0``.
    beta : float
        Fixed penalty parameter.
    tol : float
        Stop when ``||grad f_beta||_F < tol``.
    stage_tol : float, optional
        Also stop when ``||G||_F < stage_tol * max(1, ||A X||_F)`` (used by
        Algorithm 2 for the inner stage).
    rng, xi_bounds : optional
        Randomized step factor ``xi ~ U[lo, hi]`` (Algorithm 2).
    recorder, clock : optional
        Shared snapshot recorder and global clock, used by Algorithm 2 to
        produce a single convergence history over all stages.
    """
    counters = Counters() if counters is None else counters
    tpm = TPM(problem.matvec, problem.n, problem.p, beta, counters)
    now = Timer() if clock is None else clock

    X = np.array(X0, dtype=float)
    fval, AX = tpm.f_ax(X)
    G = tpm.grad_from(X, AX)
    window: list[float] = [fval]
    S_prev = Z_prev = None
    status = "max_iter"
    k = -1

    for k in range(max_iter):
        gnorm = float(np.linalg.norm(G, "fro"))
        if gnorm < tol:
            status = "converged"
            break
        if stage_tol is not None and gnorm < stage_tol * max(1.0, float(np.linalg.norm(AX, "fro"))):
            status = "stage"
            break
        if recorder is not None:
            now.checkpoint(recorder, X, counters.iters)

        gamma = _clip(bb_step(k, S_prev, Z_prev, gamma_init), gamma_lo, gamma_hi)
        if rng is not None and xi_bounds is not None:
            gamma *= rng.uniform(xi_bounds[0], xi_bounds[1])

        try:
            s, f_new, AX_new, _ = gll_search(
                tpm.f_ax, X, G, gamma, max(window[-memory - 1:]), delta=delta, lam=lam
            )
        except LineSearchFailure:
            status = "line_search"
            break

        X_new = X - s * G
        G_new = tpm.grad_from(X_new, AX_new)

        S_prev, Z_prev = X_new - X, G_new - G
        X, G, AX, fval = X_new, G_new, AX_new, f_new
        window.append(fval)
        if len(window) > memory + 1:
            window.pop(0)
        counters.iters += 1

    if status == "max_iter" and k >= 0 and float(np.linalg.norm(G, "fro")) < tol:
        status = "converged"
    return SolverResult(
        method="SympEigPen-B",
        X=X,
        fval=fval,
        gnorm=float(np.linalg.norm(G, "fro")),
        iters=counters.iters,
        status=status,
        seconds=now(),
        counters=counters.as_dict(),
        history=[] if recorder is None else recorder.history,
    )


# ---------------------------------------------------------------------------
# Algorithm 2
# ---------------------------------------------------------------------------


def sympeigpen(
    problem,
    X0: np.ndarray,
    beta0: float,
    *,
    tol: float = 1e-7,
    eta: float = 1.1,
    stage_tol0: float = 0.1,
    stage_decay: float = 0.1,
    xi_bounds: tuple[float, float] = (0.99, 1.0),
    seed: int | None = None,
    max_stages: int = 200,
    max_iter: int = 100_000,
    policy: str = "adaptive",
    beta_floor: float | None = None,
    recorder: SnapshotRecorder | None = None,
    clock: Timer | None = None,
    **bb_kwargs,
) -> SolverResult:
    """Algorithm 2 of the paper (``SympEigPen``).

    Each stage runs Algorithm 1 with a fixed penalty and randomized step
    factors until ``||grad f_beta(X)||_F < eps_i * max(1, ||A X||_F)``, then
    performs a symplectic Rayleigh--Ritz recovery, updates
    ``beta <- eta * max_j (D_fin)_jj`` and restarts from
    ``S (I - D/beta)^{1/2}`` with ``eps_{i+1} = stage_decay * eps_i``.

    ``policy`` selects the penalty update: ``"adaptive"`` (the paper's
    Algorithm 2, ``eta * max_j D_jj``), ``"fixed"`` (keep ``beta0``) or
    ``"geometric"`` (``2 * beta``); the last two are the ablation baselines of
    Section 4.3.

    ``beta_floor`` is an optional safeguard.  The exactness theory requires
    ``beta > d_p``, which the SRR update does not guarantee on its own; with
    ``beta_floor = problem.beta_sug`` the penalty stays above the heuristic
    value, which always satisfies ``beta > d_p``.
    """
    counters = Counters()
    clock = Timer() if clock is None else clock
    rng = np.random.default_rng(seed)

    X = np.array(X0, dtype=float)
    beta = float(beta0)
    stage_tol = float(stage_tol0)
    status = "max_stages"
    stage = 0
    stage_log = []
    history: list[tuple[float, np.ndarray]] = []

    for stage in range(max_stages):
        iters_before = counters.iters
        res = sympeigpen_b(
            problem,
            X,
            beta,
            tol=tol,
            counters=counters,
            recorder=recorder,
            clock=clock,
            stage_tol=stage_tol,
            rng=rng,
            xi_bounds=xi_bounds,
            max_iter=max_iter,
            **bb_kwargs,
        )
        stage_log.append({"stage": stage, "beta": beta, "eps": stage_tol,
                          "gnorm": res.gnorm, "iters": counters.iters - iters_before,
                          "status": res.status})
        X = res.X
        if res.status == "converged":
            status = "converged"
            break
        if res.status != "stage":
            status = res.status
            break

        # --- symplectic Rayleigh--Ritz restart -----------------------------
        S, D = srr(X, problem.matvec)
        counters.srr += 1
        counters.matvecs += 1  # A S inside SRR
        if policy == "adaptive":
            beta = eta * float(np.max(D))
        elif policy == "fixed":
            beta = beta0
        elif policy == "geometric":
            beta = 2.0 * beta
        else:
            raise ValueError(f"unknown penalty policy '{policy}'")
        if beta_floor is not None:
            beta = max(beta, float(beta_floor))
        Dm = np.asarray(D, dtype=float)
        X = S * np.sqrt(np.clip(1.0 - Dm / beta, 0.0, None))[None, :]
        stage_tol *= stage_decay
        if recorder is not None:
            clock.checkpoint(recorder, X)  # one snapshot per restart

    if recorder is not None:
        history = recorder.history

    final = TPM(problem.matvec, problem.n, problem.p, beta, counters)
    fval, AX = final.f_ax(X)
    gnorm = float(np.linalg.norm(final.grad_from(X, AX), "fro"))
    return SolverResult(
        method="SympEigPen",
        X=X,
        fval=fval,
        gnorm=gnorm,
        iters=counters.iters,
        status=status,
        seconds=clock(),
        counters=counters.as_dict(),
        history=history,
        extra={"beta": beta, "stages": stage + 1, "stage_log": stage_log},
    )


# ===================== sympeigpen/solvers/gd.py =====================


import numpy as np





def gradient_descent(
    problem,
    X0: np.ndarray,
    beta: float,
    *,
    tol: float = 1e-7,
    delta: float = 0.5,
    lam: float = 1e-8,
    gamma_init: float = 1e-4,
    gamma_hi: float = 1e5,
    max_iter: int = 200_000,
    stagnation_window: int = 100,
    counters: Counters | None = None,
    recorder: SnapshotRecorder | None = None,
    clock: Timer | None = None,
) -> SolverResult:
    """Gradient descent with a monotone Armijo line search."""
    counters = Counters() if counters is None else counters
    tpm = TPM(problem.matvec, problem.n, problem.p, beta, counters)
    now = Timer() if clock is None else clock

    X = np.array(X0, dtype=float)
    fval, AX = tpm.f_ax(X)
    G = tpm.grad_from(X, AX)
    step = gamma_init
    status = "max_iter"
    stagnant = 0

    for it in range(max_iter):
        gnorm = float(np.linalg.norm(G, "fro"))
        if gnorm < tol:
            status = "converged"
            break
        if recorder is not None:
            now.checkpoint(recorder, X, it)

        trial = min(2.0 * step, gamma_hi)
        g2 = float(np.sum(G * G))
        try:
            f_new, AX_new = tpm.f_ax(X - trial * G)
            nls = 0
            while f_new > fval - lam * trial * g2:
                nls += 1
                if nls > 100:
                    raise LineSearchFailure("Armijo search exceeded 100 trials")
                trial *= delta
                f_new, AX_new = tpm.f_ax(X - trial * G)
        except LineSearchFailure:
            status = "stagnation"
            break

        decrease = fval - f_new
        X = X - trial * G
        G = tpm.grad_from(X, AX_new)
        step = trial
        fval = f_new
        counters.iters += 1

        # Numerical stagnation: the objective no longer decreases measurably
        # or the step size has collapsed.
        if decrease <= 1e-16 * (1.0 + abs(fval)) or trial <= 1e-15:
            stagnant += 1
            if stagnant >= stagnation_window:
                status = "stagnation"
                break
        else:
            stagnant = 0

    return SolverResult(
        method="GD",
        X=X,
        fval=fval,
        gnorm=float(np.linalg.norm(G, "fro")),
        iters=counters.iters,
        status=status,
        seconds=now(),
        counters=counters.as_dict(),
        history=[] if recorder is None else recorder.history,
    )


# ===================== sympeigpen/solvers/riemannian.py =====================


import numpy as np




_STEP_RULES = ("manopt", "bb")
_LINE_SEARCHES = ("zh", "gll")


def riemannian_grad(X: np.ndarray, AX: np.ndarray, p: int, rho: float) -> np.ndarray:
    """Riemannian gradient of ``1/2 <X, A X>`` (Section 3.4)."""
    JX = apply_J(X)
    Jp = symplectic_matrix(p)
    W = X.T @ X
    B = X.T @ AX
    K = np.linalg.solve(W, JX.T @ AX)
    return AX - JX @ K + 0.5 * rho * X @ (B + Jp @ B @ Jp)


def reduced_cayley(X: np.ndarray, Z: np.ndarray, t: float, p: int) -> np.ndarray:
    """Reduced Cayley retraction along ``Z`` with step ``t``."""
    Jp = symplectic_matrix(p)
    C = X.T @ apply_J(Z)
    D = Z.T @ apply_J(Z)
    JpC = Jp @ C
    eye = np.eye(2 * p)
    Kt = eye + 0.5 * t * JpC + 0.25 * t * t * (JpC @ JpC - Jp @ D)
    M = 2.0 * X + t * Z + t * X @ JpC
    return -X + np.linalg.solve(Kt.T, M.T).T


def riemannian_gradient(
    problem,
    X0: np.ndarray,
    *,
    p: int | None = None,
    rho: float = 0.5,
    step_rule: str = "manopt",
    line_search: str = "zh",
    zh_beta: float = 1e-4,
    zh_delta: float = 0.1,
    zh_alpha: float = 0.85,
    tol: float = 1e-6,
    ftol: float = 1e-12,
    delta: float = 0.5,
    lam: float = 1e-8,
    memory: int = 50,
    gamma_init: float = 1e-3,
    gamma_lo: float = 1e-8,
    gamma_hi: float = 1e5,
    max_iter: int = 50_000,
    time_limit: float | None = None,
    counters: Counters | None = None,
    recorder: SnapshotRecorder | None = None,
    clock: Timer | None = None,
    rng: np.random.Generator | None = None,
) -> SolverResult:
    """Riemannian gradient method with a nonmonotone line search.

    Parameters
    ----------
    step_rule : {"manopt", "bb"}
        Trial step size; see the module docstring.
    line_search : {"zh", "gll"}
        ``"zh"`` is the Zhang--Hager scheme used with ``step_rule="manopt"``;
        ``"gll"`` is the window maximum used by the penalty methods.
    """
    if step_rule not in _STEP_RULES:
        raise ValueError(f"unknown step rule '{step_rule}'")
    if line_search not in _LINE_SEARCHES:
        raise ValueError(f"unknown line search '{line_search}'")

    counters = Counters() if counters is None else counters
    p = problem.p if p is None else p
    Jp = symplectic_matrix(p)
    now = Timer() if clock is None else clock
    deadline = None if time_limit is None else time_limit  # measured by `now`
    t_start = now()

    X = np.array(X0, dtype=float)
    counters.matvecs += 1
    AX = problem.matvec(X)
    counters.f_evals += 1
    g = riemannian_grad(X, AX, p, rho)
    fval = 0.5 * float(np.sum(X * AX))

    window: list[float] = [fval]
    f_prev = fval
    cval, qval = fval, 1.0          # Zhang--Hager reference
    S_prev = Z_prev = None
    status = "max_iter"
    k = -1
    t_used = gamma_init

    for k in range(max_iter):
        if deadline is not None and now() - t_start > deadline:
            status = "timeout"
            break
        gnorm = float(np.linalg.norm(g, "fro"))
        if gnorm < tol:
            status = "converged"
            break
        if recorder is not None:
            now.checkpoint(recorder, X, k)

        # ---- trial step ---------------------------------------------------
        if step_rule == "manopt":
            # Nocedal--Wright (3.60) / Manopt rule: 2|df| / |Df[Z]|
            dfz = float(np.sum(AX * g))          # -Df[-g]
            gamma = gamma_init
            if k > 0 and dfz != 0.0:
                gamma = 2.0 * abs(fval - f_prev) / abs(dfz)
            if not np.isfinite(gamma) or gamma <= 0.0:
                gamma = gamma_init
        else:
            gamma = bb_step(k, S_prev, Z_prev, gamma_init)
            if rng is not None:
                gamma *= rng.uniform(0.99, 1.0)
        gamma = float(min(gamma_hi, max(gamma_lo, gamma)))

        deriv = -float(np.sum(AX * g))           # Df[-g]
        if line_search == "zh":
            ref, c = cval, zh_beta
        else:
            ref, c = max(window[-memory - 1:]), lam
        armijo = deriv < 0.0

        s = gamma
        nls = 0
        while True:
            X_new = reduced_cayley(X, -g, s, p)
            counters.matvecs += 1
            AX_new = problem.matvec(X_new)
            counters.f_evals += 1
            f_new = 0.5 * float(np.sum(X_new * AX_new))
            if armijo:
                accepted = f_new <= ref + c * s * deriv
            else:
                accepted = f_new <= ref
            if accepted:
                break
            nls += 1
            if nls > 100:
                status = "line_search"
                break
            s *= (zh_delta if line_search == "zh" else delta)
        if status == "line_search":
            break
        t_used = s

        g_new = riemannian_grad(X_new, AX_new, p, rho)
        S_prev, Z_prev = X_new - X, g_new - g
        f_old = fval
        f_prev = fval
        X, AX, g, fval = X_new, AX_new, g_new, f_new
        counters.iters += 1
        window.append(fval)
        if len(window) > memory + 1:
            window.pop(0)
        if line_search == "zh":
            q_old = qval
            qval = zh_alpha * q_old + 1.0
            cval = (zh_alpha * q_old * cval + fval) / qval
        if abs(f_old - fval) < ftol:
            status = "converged_function"
            break

    return SolverResult(
        method="Riemannian",
        X=X,
        fval=fval,
        gnorm=float(np.linalg.norm(g, "fro")),
        iters=counters.iters,
        status=status,
        seconds=now(),
        counters=counters.as_dict(),
        history=[] if recorder is None else recorder.history,
        extra={"step": t_used, "step_rule": step_rule, "line_search": line_search},
    )


# ===================== sympeigpen/solvers/scipy_solvers.py =====================


import time

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, eigs





class _Converged(Exception):
    """Raised from the objective wrapper to stop SciPy at the target accuracy."""


class _TimeLimit(Exception):
    """Raised from the objective wrapper when the wall-clock limit is hit."""


class _PenaltyCallback:
    """Vectorized objective/gradient with counters and gradient-based stopping."""

    def __init__(self, tpm: TPM, shape, tol: float, deadline: float | None,
                 recorder: SnapshotRecorder | None = None, clock: Timer | None = None):
        self.tpm = tpm
        self.recorder = recorder
        self.clock = clock if clock is not None else Timer()
        self.shape = shape
        self.tol = tol
        self.deadline = deadline
        self._x_last = None
        self._payload = None
        self.x_best = None
        self.gnorm = np.inf

    # -- helpers -----------------------------------------------------------

    def _check_time(self):
        if self.deadline is not None and self.clock() > self.deadline:
            raise _TimeLimit

    def _eval(self, x):
        """Return ``(f, G, AX)`` sharing a single matvec (cached by ``x``)."""
        if self._x_last is not None and np.array_equal(x, self._x_last):
            return self._payload
        X = x.reshape(self.shape)
        fval, AX = self.tpm.f_ax(X)
        G = self.tpm.grad_from(X, AX)
        self._x_last = x.copy()
        self._payload = (fval, G, AX)
        if self.recorder is not None:
            self.clock.checkpoint(self.recorder, X, self.tpm.counters.f_evals)
        return self._payload

    # -- interface used by scipy ------------------------------------------

    def f(self, x):
        self._check_time()
        return self._eval(x)[0]

    def fg(self, x):
        self._check_time()
        fval, G, _ = self._eval(x)
        self.gnorm = float(np.linalg.norm(G, "fro"))
        self.x_best = x.copy()
        if self.gnorm < self.tol:
            raise _Converged
        return fval, G.ravel()


def _run_scipy(method: str, problem, X0, beta, *, tol, maxfun, maxls, time_limit,
               counters: Counters | None = None,
               recorder: SnapshotRecorder | None = None,
               clock: Timer | None = None) -> SolverResult:
    counters = Counters() if counters is None else counters
    tpm = TPM(problem.matvec, problem.n, problem.p, beta, counters)
    now = Timer() if clock is None else clock
    deadline = None if time_limit is None else now() + time_limit
    wrapper = _PenaltyCallback(tpm, X0.shape, tol, deadline, recorder, now)

    options = {"maxfun": int(maxfun), "ftol": 0.0, "gtol": 0.0}
    if method == "L-BFGS-B":
        options["maxls"] = int(maxls)
    else:
        options["xtol"] = 0.0

    x0 = np.asarray(X0, dtype=float).ravel()
    status = "maxfun"
    message = ""
    try:
        res = minimize(wrapper.fg, x0, jac=True, method=method, options=options)
        x_final = res.x
        nit = int(getattr(res, "nit", 0))
        message = str(res.message)
        status = "converged" if res.success else "maxfun"
    except _Converged:
        x_final = wrapper.x_best
        nit = counters.iters
        status = "converged"
        message = "penalty gradient below tol"
    except _TimeLimit:
        x_final = wrapper.x_best if wrapper.x_best is not None else x0
        nit = counters.iters
        status = "timeout"
        message = "wall-clock limit"

    return SolverResult(
        method=method,
        X=np.asarray(x_final, dtype=float).reshape(X0.shape),
        fval=float("nan"),
        gnorm=float(wrapper.gnorm),
        iters=nit,
        status=status,
        seconds=now(),
        counters=counters.as_dict(),
        history=[] if recorder is None else recorder.history,
        extra={"message": message},
    )


def lbfgsb(problem, X0, beta, *, tol: float = 1e-7, maxfun: int = 1_000_000,
           maxls: int = 100, time_limit: float | None = 3600.0,
           counters: Counters | None = None,
           recorder: SnapshotRecorder | None = None,
           clock: Timer | None = None) -> SolverResult:
    """``scipy.optimize.minimize(method="L-BFGS-B")`` on the penalty model."""
    return _run_scipy("L-BFGS-B", problem, X0, beta, tol=tol, maxfun=maxfun,
                      maxls=maxls, time_limit=time_limit, counters=counters,
                      recorder=recorder, clock=clock)


def tnc(problem, X0, beta, *, tol: float = 1e-7, maxfun: int = 1_000_000,
        time_limit: float | None = 3600.0,
        counters: Counters | None = None,
        recorder: SnapshotRecorder | None = None,
        clock: Timer | None = None) -> SolverResult:
    """``scipy.optimize.minimize(method="TNC")`` on the penalty model."""
    return _run_scipy("TNC", problem, X0, beta, tol=tol, maxfun=maxfun,
                      maxls=100, time_limit=time_limit, counters=counters,
                      recorder=recorder, clock=clock)


# ---------------------------------------------------------------------------
# eigs baseline
# ---------------------------------------------------------------------------


class EigsResult:
    """Reference eigenspace computed with ARPACK."""

    __slots__ = ("X", "d", "seconds", "status", "residual")

    def __init__(self, X, d, seconds, status, residual):
        self.X = X
        self.d = d
        self.seconds = seconds
        self.status = status
        self.residual = residual


def eigs_reference(problem, *, tol: float = 1e-10, seed: int = 42,
                   time_limit: float | None = None,
                   maxiter: int | None = 5000) -> EigsResult:
    """Compute the ``2p`` smallest symplectic eigenpairs with ``scipy eigs``.

    ARPACK is applied to the positive-definite Hamiltonian matrix ``J_n A``
    through a :class:`LinearOperator`, so the sparse families are never
    densified.  The returned basis consists of the real and imaginary parts
    of the eigenvectors of the ``p`` smallest positive eigenvalues.
    """
    p = problem.p
    dim = 2 * problem.n
    timer = Timer()

    def matvec(v):
        return apply_J(problem.matvec(v.reshape(dim, 1)).ravel())

    op = LinearOperator((dim, dim), matvec=matvec, dtype=float)
    v0 = np.random.default_rng(seed).standard_normal(dim)
    try:
        lam, vec = eigs(op, k=2 * p, which="SM", tol=tol, v0=v0, maxiter=maxiter)
    except Exception as exc:  # ARPACK did not converge, ...
        return EigsResult(None, None, timer(), f"failed: {exc}", np.inf)

    # Eigenvalues of J_n A are +-i d: rotate them onto the real axis.
    d_all = np.real(-1j * lam)
    order = np.argsort(d_all)
    pos = order[d_all[order] > 0][:p]
    if pos.size < p:
        return EigsResult(None, None, timer(), "failed: spectrum", np.inf)
    d = np.sort(d_all[pos])

    X = np.empty((dim, 2 * p), dtype=float)
    residual = 0.0
    for j, idx in enumerate(pos):
        v = vec[:, idx]
        X[:, j] = v.real
        X[:, p + j] = v.imag
        # Eigenpair residual of J_n A v = i d v, relative to ||v||.
        r = apply_J(problem.matvec(v.real.reshape(dim, 1) + 1j * v.imag.reshape(dim, 1)).ravel())
        r = r - 1j * d_all[idx] * v
        residual = max(residual, float(np.linalg.norm(r) / np.linalg.norm(v)))
    order_pairs = np.concatenate((np.arange(p), np.arange(p, 2 * p)))
    return EigsResult(X[:, order_pairs], d, timer(), "ok", residual)


# ===================== sympeigpen/problems.py =====================


from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh




# ---------------------------------------------------------------------------
# Spectral utilities
# ---------------------------------------------------------------------------


def _extreme_eigenvalues(A, *, large: bool, rng: np.random.Generator):
    """Return ``(lambda_min, lambda_max)`` of a symmetric matrix."""
    dim = A.shape[0]
    if not large:
        dense = A.toarray() if sp.issparse(A) else np.asarray(A)
        w = np.linalg.eigvalsh(dense)
        return float(w[0]), float(w[-1])

    v0 = rng.standard_normal(dim)
    hi = float(eigsh(A, k=1, which="LA", v0=v0, return_eigenvectors=False)[0])
    try:  # well-conditioned spectra converge immediately
        lo = float(eigsh(A, k=1, which="SA", v0=v0, return_eigenvectors=False,
                         maxiter=200)[0])
    except Exception:  # ill-conditioned spectrum: use a factorization instead
        lo = _smallest_eigenvalue_via_inverse(A, v0)
    return lo, hi


def _smallest_eigenvalue_via_inverse(A, v0) -> float:
    """Smallest eigenvalue of an SPD matrix via ``lambda_max(A^{-1})``."""
    from scipy.linalg import cho_factor, cho_solve
    from scipy.sparse.linalg import LinearOperator

    if sp.issparse(A):
        from scipy.sparse.linalg import splu

        factor = splu(A.tocsc())
        op = LinearOperator(A.shape, matvec=factor.solve, dtype=float)
    else:
        factor = cho_factor(np.asarray(A), lower=True, check_finite=False)
        op = LinearOperator(A.shape,
                            matvec=lambda v: cho_solve(factor, v, check_finite=False),
                            dtype=float)
    lam_max_inv = float(eigsh(op, k=1, which="LA", v0=v0, return_eigenvectors=False)[0])
    return 1.0 / lam_max_inv


# ---------------------------------------------------------------------------
# Problem container
# ---------------------------------------------------------------------------


@dataclass
class Problem:
    """An SPD matrix ``A`` together with the target number of pairs ``p``."""

    name: str
    n: int
    p: int
    kind: str
    _matvec: object = field(repr=False)
    trace: float
    _dense: Optional[np.ndarray] = field(default=None, repr=False)
    _dense_factory: object = field(default=None, repr=False)

    @property
    def dim(self) -> int:
        """Ambient dimension ``2n``."""
        return 2 * self.n

    @property
    def ncols(self) -> int:
        """Number of columns of the unknown ``2p``."""
        return 2 * self.p

    @property
    def beta_sug(self) -> float:
        """The heuristic penalty ``tr(A) / (n - p + 1)`` of Section 3.3."""
        return self.trace / (self.n - self.p + 1)

    def matvec(self, X: np.ndarray) -> np.ndarray:
        """Return ``A @ X``."""
        return self._matvec(X)

    def dense(self, max_dim: int = 4000) -> np.ndarray:
        """Return a dense copy of ``A`` (only for modest ``2n``)."""
        if self._dense is not None:
            return self._dense
        if self.dim > max_dim:
            raise ValueError(f"matrix of dimension {self.dim} is too large to densify")
        if self._dense_factory is None:
            raise ValueError(f"problem '{self.name}' does not provide a dense matrix")
        self._dense = np.asarray(self._dense_factory(), dtype=float)
        return self._dense


# ---------------------------------------------------------------------------
# Random matrix families
# ---------------------------------------------------------------------------


def _to_csr(A) -> sp.csr_matrix:
    return A.tocsr() if sp.issparse(A) else sp.csr_matrix(np.asarray(A))


def dense_spd(n: int, p: int, *, seed: int = 0, variant: str = "legacy") -> Problem:
    """Dense SPD matrix with spectrum mapped to ``[1, n]``.

    The construction is ``A = (G + G^T)/2`` with ``G`` standard normal,
    followed by an affine rescaling so that ``sigma_min(A) = 1`` and
    ``sigma_max(A) = n``.  With ``variant="legacy"`` (the default and the
    setting used for the published dense results), ``G`` is drawn from the
    legacy ``np.random.RandomState(seed)`` stream.  With
    ``variant="wigner"``, the same construction uses the modern
    ``np.random.default_rng(seed)`` stream.
    """
    if variant in ("legacy", "wigner"):
        if variant == "legacy":
            G = np.random.RandomState(seed).standard_normal((2 * n, 2 * n))
        else:
            G = np.random.default_rng(seed).standard_normal((2 * n, 2 * n))
        A = G
        A += A.T          # in-place symmetrize (numpy aliasing-safe)
        A *= 0.5
    else:
        raise ValueError(f"unknown dense variant '{variant}'")
    if A.shape[0] <= 1200:
        w = np.linalg.eigvalsh(A)
        lo, hi = float(w[0]), float(w[-1])
    else:
        # possibly indefinite: use the algebraic extremes via ARPACK
        lo, hi = _extreme_eigenvalues(A, large=True,
                                      rng=np.random.default_rng(seed + 7))
    scale = (n - 1.0) / (hi - lo)
    diag = np.arange(2 * n)
    A[diag, diag] -= lo          # A <- A - lo*I  (diagonal only!)
    np.multiply(A, scale, out=A)
    A[diag, diag] += 1.0         # A <- s*A + I   (diagonal only!)
    return Problem(
        name="dense", n=n, p=p, kind="dense", _matvec=lambda X, A=A: A @ X,
        trace=float(np.trace(A)), _dense=A, _dense_factory=lambda A=A: A,
    )


def sparse_spd(n: int, p: int, *, seed: int = 0, density: float | None = None) -> Problem:
    """Sparse SPD matrix with spectrum mapped to ``[1, n]``."""
    dim = 2 * n
    rng = np.random.default_rng(seed)
    density = min(100.0 / n, 1.0) if density is None else density
    S = sp.random(dim, dim, density=density, format="csr", random_state=rng)
    A = _to_csr(S + S.T)
    lo, hi = _extreme_eigenvalues(A, large=(dim > 1200), rng=rng)
    scale = (n - 1.0) / (hi - lo)
    A = _to_csr((A - lo * sp.identity(dim, format="csr")) * scale) + sp.identity(dim, format="csr")
    diag = np.asarray(A.diagonal()).sum()
    return Problem(
        name="sparse", n=n, p=p, kind="sparse", _matvec=lambda X, A=A: A @ X,
        trace=float(diag), _dense_factory=lambda A=A: A.toarray(),
    )


def lowrank_spd(n: int, p: int, *, seed: int = 0, rank: int = 10) -> Problem:
    """``A = B + C C^T`` with sparse ``B`` (spectrum ``[1, n]``) and
    ``sigma_max(C C^T) = n``.
    """
    B = sparse_spd(n, p, seed=seed)
    dim = 2 * n
    rng = np.random.default_rng(seed + 1)
    C = rng.uniform(-1.0, 1.0, size=(dim, rank))
    smax = np.linalg.norm(C, 2) ** 2  # sigma_max(C C^T) without forming C C^T
    C = C * np.sqrt(n / smax)

    def matvec(X, B=B, C=C):
        return B.matvec(X) + C @ (C.T @ X)

    trace = B.trace + float(np.sum(C * C))
    return Problem(name="lowrank", n=n, p=p, kind="lowrank", _matvec=matvec,
                   trace=trace, _dense_factory=lambda B=B, C=C: B.dense() + C @ C.T)


# ---------------------------------------------------------------------------
# Disordered spring--mass lattice (Section 4.4)
# ---------------------------------------------------------------------------


def lattice_spd(
    grid: int = 10,
    p: int = 10,
    *,
    k0: float = 0.1,
    kappa: float = 1.0,
    mass_disorder: float = 0.2,
    seed: int = 0,
    scale_to: float = 100.0,
) -> Problem:
    """Low-frequency normal modes of a disordered spring--mass lattice.

    Hamiltonian (Nachtergaele, Sims and Stolz, Sec. 2)

        H(q, pi) = 1/2 sum_i pi_i^2 / m_i + k0/2 sum_i q_i^2
                   + kappa/2 sum_{i~j} (q_i - q_j)^2,

    so that ``A_phys = diag(K, M^{-1})`` with ``K = k0 I + kappa L`` and
    ``L`` the graph Laplacian of the open ``grid x grid`` lattice.  The
    symplectic eigenvalues of ``A_phys`` are the normal-mode frequencies
    ``omega_j`` with ``K u_j = omega_j^2 M u_j``.

    The returned matrix is ``A = (scale_to / lambda_max(A_phys)) A_phys``,
    hence ``||A||_2 = scale_to``.
    """
    n = grid * grid
    rng = np.random.default_rng(seed)

    # Open rectangular grid: nearest-neighbour edges, each counted once.
    rows, cols = [], []
    for i in range(grid):
        for j in range(grid):
            k = i * grid + j
            if i + 1 < grid:
                rows.append(k)
                cols.append((i + 1) * grid + j)
            if j + 1 < grid:
                rows.append(k)
                cols.append(i * grid + j + 1)
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    vals = np.ones(rows.size)  # adjacency indicator, one entry per edge
    adj = sp.coo_matrix((vals, (rows, cols)), shape=(n, n))
    adj = adj + adj.T
    L = sp.diags(np.asarray(adj.sum(axis=1)).ravel()) - adj
    K = k0 * sp.identity(n, format="csr") + kappa * L

    masses = 1.0 + mass_disorder * rng.uniform(-1.0, 1.0, size=n)
    Minv = sp.diags(1.0 / masses)

    A_phys = sp.bmat([[K, None], [None, Minv]], format="csr")
    lam_max = eigsh(A_phys, k=1, which="LA", return_eigenvectors=False, tol=1e-10)[0]
    alpha = scale_to / lam_max
    A = A_phys * alpha
    return Problem(
        name=f"lattice{grid}x{grid}-k0={k0:g}", n=n, p=p, kind="lattice",
        _matvec=lambda X, A=A: A @ X, trace=float(A.diagonal().sum()), _dense_factory=lambda A=A: A.toarray(),
    )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_FAMILIES = ("dense", "sparse", "lowrank")


def make_problem(family: str, n: int, p: int, *, seed: int = 0,
                 variant: str = "legacy") -> Problem:
    """Dispatch on the family name used throughout the paper.

    ``dense``, ``sparse`` and ``lowrank`` are the random families of
    Section 4; ``grid:10:k0=0.1``-style strings are accepted by
    :func:`sympeigpen.problems.lattice_spd` instead.
    """
    if family == "dense":
        return dense_spd(n, p, seed=seed, variant=variant)
    if family == "sparse":
        return sparse_spd(n, p, seed=seed)
    if family in ("lowrank", "slr", "sparse-plus-low-rank"):
        return lowrank_spd(n, p, seed=seed)
    raise ValueError(f"unknown family '{family}'; choose from {_FAMILIES}")


# ===================== sympeigpen/runner.py =====================


import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np




METHODS = ("eigs", "rm", "lbfgs", "tnc", "bb", "sympeigpen", "gd")

#: Labels used in the tables and figures of the paper.
LABELS = {
    "eigs": "eigs",
    "rm": "RM",
    "lbfgs": "L-BFGS-B",
    "tnc": "TNC",
    "bb": "SympEigPen-B",
    "sympeigpen": "SympEigPen",
    "gd": "GD",
}


@dataclass
class Reference:
    """Reference eigenspace used for the accuracy measures."""

    X: np.ndarray | None
    d: np.ndarray | None
    method: str
    seconds: float
    residual: float = float("nan")

    @property
    def valid(self) -> bool:
        return self.X is not None and self.d is not None


@dataclass
class RunRecord:
    """One solver run together with the accuracy measures of the paper."""

    method: str
    family: str
    n: int
    p: int
    beta: float
    seconds: float
    iters: int
    status: str
    counters: dict = field(default_factory=dict)
    E: float | None = None
    R: float = float("nan")
    Delta: float | None = None
    D: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    history: list = field(default_factory=list, repr=False)
    solution: np.ndarray | None = field(default=None, repr=False)

    def to_json(self) -> str:
        payload = asdict(self)
        payload.pop("history", None)
        payload.pop("solution", None)
        return json.dumps(payload, default=_json_default)

    @property
    def label(self) -> str:
        return LABELS.get(self.method, self.method)


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def initial_point(problem: Problem) -> np.ndarray:
    """The initial iterate ``X0 = I_{2n}[:, [1..p, n+1..n+p]]``."""
    idx = symplectic_basis_indices(problem.n, problem.p)
    return np.eye(2 * problem.n)[:, idx]


def compute_reference(problem: Problem, *, route: str = "auto", seed: int = 42,
                      time_limit: float | None = 3600.0,
                      direct_max_dim: int = 3200,
                      validated_tol: float = 1e-10,
                      validated_residual: float = 1e-8) -> Reference:
    """Reference basis and symplectic eigenvalues.

    Three routes are available:

    ``direct``
        Dense Williamson decomposition (Lemma 2) of ``A``; exact to machine
        precision, used for ``2n <= direct_max_dim`` (an ``O(n^3)``
        eigendecomposition).
    ``validated``
        High-accuracy run of ``SympEigPen`` at tolerance ``validated_tol``,
        accepted only if the relative residue is below
        ``validated_residual``.  Used for large problems where neither a
        dense decomposition nor ARPACK's shift-free ``which="SM"`` is
        affordable.
    ``eigs``
        ARPACK on ``J_n A`` (the route of the paper for large ``n``).
    """

    if route == "auto":
        route = "direct" if problem.dim <= direct_max_dim else "validated"
    if route == "direct":
        try:
            A = problem.dense()
        except ValueError:
            route = "validated"
        else:
            timer = Timer()
            X, d = reference_basis(A, problem.p)
            return Reference(X=X, d=d, method="direct", seconds=timer())

    if route == "validated":

        timer = Timer()
        res = sympeigpen(problem, initial_point(problem), problem.beta_sug,
                         tol=validated_tol, max_iter=20_000)
        S, D = srr(res.X, problem.matvec)
        R = residue(S, D, problem.matvec)
        if np.isfinite(R) and R <= validated_residual:
            return Reference(X=S, d=np.asarray(D[: problem.p]), method="validated",
                             seconds=timer(), residual=R)
        return Reference(X=None, d=None, method="validated-failed", seconds=timer(),
                         residual=R)

    res = scipy_solvers.eigs_reference(problem, seed=seed)
    return Reference(X=res.X, d=res.d, method="eigs", seconds=res.seconds,
                     residual=res.residual)

# ---------------------------------------------------------------------------
# Solver dispatch
# ---------------------------------------------------------------------------


def _solve(method: str, problem: Problem, beta: float, *, seed: int,
           recorder: SnapshotRecorder | None, clock: Timer,
           time_limit: float | None, tol: float, kwargs: dict) -> SolverResult:
    X0 = initial_point(problem)
    if method == "bb":
        return bb.sympeigpen_b(problem, X0, beta, tol=tol, recorder=recorder,
                               clock=clock, **kwargs)
    if method == "sympeigpen":
        return bb.sympeigpen(problem, X0, beta, tol=tol, seed=seed,
                             recorder=recorder, clock=clock, **kwargs)
    if method == "gd":
        return gd.gradient_descent(problem, X0, beta, tol=tol, recorder=recorder,
                                   clock=clock, **kwargs)
    if method == "rm":
        return riemannian.riemannian_gradient(problem, X0, recorder=recorder,
                                              clock=clock,
                                              time_limit=time_limit, **kwargs)
    if method == "lbfgs":
        return scipy_solvers.lbfgsb(problem, X0, beta, tol=tol,
                                    time_limit=time_limit, recorder=recorder,
                                    clock=clock, **kwargs)
    if method == "tnc":
        return scipy_solvers.tnc(problem, X0, beta, tol=tol,
                                 time_limit=time_limit, recorder=recorder,
                                 clock=clock, **kwargs)
    raise ValueError(f"unknown method '{method}'")


def run(
    method: str,
    problem: Problem,
    *,
    beta: float | None = None,
    reference: Reference | None = None,
    seed: int = 0,
    record: bool = False,
    time_limit: float | None = 3600.0,
    tol: float = 1e-7,
    **kwargs,
) -> RunRecord:
    """Run ``method`` on ``problem`` and return the measured record."""
    beta = problem.beta_sug if beta is None else float(beta)
    n, p = problem.n, problem.p

    if method == "eigs":
        res = eigs_reference(problem, seed=seed, time_limit=time_limit)
        if res.X is None:
            return RunRecord(method=method, family=problem.name, n=n, p=p, beta=beta,
                             seconds=res.seconds, iters=0, status=res.status)
        D = np.concatenate((res.d, res.d))
        rec = RunRecord(
            method=method, family=problem.name, n=n, p=p, beta=beta,
            seconds=res.seconds, iters=0, status=res.status,
            counters={"matvecs": 0, "f_evals": 0, "g_evals": 0, "iters": 0, "srr": 0},
            R=residue(res.X, D, problem.matvec), D=D.tolist(),
            extra={"reference": "eigs"}, solution=res.X,
        )
        if reference is not None and reference.valid:
            rec.E = subspace_error(res.X, reference.X)
            rec.Delta = relative_eigenvalue_error(res.d, reference.d)
        return rec

    recorder = SnapshotRecorder() if record else None
    clock = Timer()
    result = _solve(method, problem, beta, seed=seed, recorder=recorder, clock=clock,
                    time_limit=time_limit, tol=tol, kwargs=kwargs)

    # Final symplectic Rayleigh--Ritz recovery (timed).
    S_fin, D_fin = srr(result.X, problem.matvec)
    seconds = clock()

    rec = RunRecord(
        method=method, family=problem.name, n=n, p=p, beta=beta,
        seconds=seconds, iters=result.iters, status=result.status,
        counters=dict(result.counters),
        R=residue(S_fin, D_fin, problem.matvec),
        D=D_fin.tolist(),
        extra={**result.extra, "gnorm": result.gnorm},
        history=list(result.history),
        solution=S_fin,
    )
    rec.counters["srr"] = rec.counters.get("srr", 0) + 1  # the final recovery
    if reference is not None and reference.valid:
        rec.E = subspace_error(S_fin, reference.X)
        rec.Delta = relative_eigenvalue_error(D_fin, reference.d)
    return rec


def save_records(records: list[RunRecord], path: str | Path) -> None:
    """Append records to a JSON-lines file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.to_json() + "\n")


# ===================== sympeigpen/tables.py =====================


import csv
import json
from pathlib import Path

import numpy as np




def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def fmt(x, *, digits: int = 2, missing: str = "--") -> str:
    """Format a number in scientific notation (``1.23e-05``) or ``--``."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return missing
    x = float(x)
    if x == 0.0:
        return "0"
    if 1e-2 <= abs(x) < 1e3:
        return f"{x:.{digits}f}"
    return f"{x:.{digits - 1}e}"


def latex_table(header: list[str], rows: list[list[str]], *, caption: str,
                label: str, align: str | None = None, small: bool = True) -> str:
    """Render a booktabs-free LaTeX table (horizontal rules only)."""
    align = align or ("l" + "r" * (len(header) - 1))
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small" if small else "",
        rf"\begin{{tabular}}{{{align}}}",
        r"\hline",
        " & ".join(header) + r" \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(" & ".join(row) + r" \\")
    lines += [
        r"\hline",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(line for line in lines if line)


def write_csv(path: str | Path, records: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    keys = list(records[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k) for k in keys})


def write_json(path: str | Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)


# ===================== sympeigpen/plotting.py =====================


from pathlib import Path

import numpy as np



_STYLE = {
    "rm": dict(label="Riemannian", linestyle=(0, (1, 1.5)), linewidth=3.6, color="#1f77b4"),
    "lbfgs": dict(label="TPM-LBFGS", linestyle="--", linewidth=3.2, color="#ff7f0e"),
    "tnc": dict(label="TPM-TNC", linestyle="-.", linewidth=3.2, color="#2ca02c"),
    "sympeigpen": dict(label="TPM-SympEigPen", linestyle="-", linewidth=3.2, color="#d62728"),
}


def _mpl():
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("plotting requires matplotlib; install with `pip install .[plot]`") from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 16,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
    return plt


def plot_convergence(histories: dict, *, family: str, panels, outfile: str | Path,
                     ylabel: str = "Golub-Werman Subspace Error") -> Path:
    """Draw the six-panel convergence figure of one matrix family.

    Parameters
    ----------
    histories : dict
        ``{(n, p, method): [(seconds, subspace_error), ...]}``.
    family : str
        Family name used in the subplot titles.
    panels : list
        ``[(n, p), ...]`` in reading order.
    outfile : path
        Destination ``.png``/``.pdf``.
    """
    plt = _mpl()
    family_title = "Sparse+Lowrank" if family == "lowrank" else family.capitalize()
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4), sharey=False)
    axes = np.atleast_2d(axes)
    for ax, (n, p) in zip(axes.ravel(), panels):
        for method, style in _STYLE.items():
            data = histories.get((n, p, method))
            if not data:
                continue
            ts = np.array([t for t, _ in data], dtype=float)
            es = np.array([e for _, e in data], dtype=float)
            mask = np.isfinite(es) & (es > 0)
            if not mask.any():
                continue
            ax.semilogy(ts[mask], es[mask], markevery=max(1, mask.sum() // 25),
                        markersize=4.0, **style)
        ax.set_title(f"{family_title} $A$, $n={n}$, $p={p}$", fontsize=16)
        ax.set_xlabel("Wall-clock time (seconds)")
        ax.set_ylabel(ylabel if ax is axes.ravel()[0] else "")
        ax.grid(True, which="both", alpha=0.3)
    handles = [plt.Line2D([], [], **style) for style in _STYLE.values()]
    fig.legend(handles, [s["label"] for s in _STYLE.values()], loc="upper center",
               ncol=4, frameon=True, fancybox=True, fontsize=17, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile)
    plt.close(fig)
    return outfile


# ===================== sympeigpen/experiments/_common.py =====================


import json
import time
from pathlib import Path

import numpy as np





def solver_kwargs(method: str, settings: Settings, *, policy: str | None = None) -> dict:
    """Method-specific keyword arguments taken from :class:`Settings`."""
    if method == "sympeigpen":
        kwargs = settings.algo2_kwargs()
        if policy is not None:
            kwargs["policy"] = policy
        return kwargs
    if method == "bb":
        return settings.bb_kwargs()
    if method == "gd":
        return settings.gd_kwargs()
    if method == "rm":
        return settings.rm_kwargs()
    return {}


def make(family: str, n: int, p: int, settings: Settings) -> Problem:
    return make_problem(family, n, p, seed=settings.seed)


def run_method(method: str, problem: Problem, beta: float | None, reference: Reference | None,
               settings: Settings, *, record: bool = False, policy: str | None = None,
               time_limit: float | None = None) -> RunRecord:
    """Run one method with the settings of the paper."""
    kwargs = dict(tol=settings.tol)
    kwargs.update(solver_kwargs(method, settings, policy=policy))
    if method == "sympeigpen" and settings.beta_floor:
        kwargs["beta_floor"] = problem.beta_sug
    return run(
        method,
        problem,
        beta=beta,
        reference=reference,
        seed=settings.seed,
        record=record,
        time_limit=settings.time_limit if time_limit is None else time_limit,
        **kwargs,
    )


def subspace_history(record: RunRecord, reference: Reference) -> list[tuple[float, float]]:
    """Map a run's snapshots to ``(seconds, subspace error)`` pairs."""

    if not reference.valid:
        return []
    errors = {}
    for seconds, X in record.history:
        try:
            errors[float(seconds)] = subspace_error(X, reference.X)
        except np.linalg.LinAlgError:  # pragma: no cover - numerical accident
            continue
    if record.E is not None:
        errors[record.seconds] = record.E
    return list(errors.items())


class Results:
    """Collect records and write JSON / CSV / LaTeX side by side."""

    def __init__(self, outdir: str | Path, name: str):
        self.dir = Path(outdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.records: list[RunRecord] = []
        self.started = time.time()

    def add(self, record: RunRecord) -> RunRecord:
        self.records.append(record)
        return record

    def table(self, rows: list[dict], *, path: str) -> Path:
        path = self.dir / path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2, default=str)
        return path

    def dump(self) -> dict:

        payload = {
            "experiment": self.name,
            "seconds": time.time() - self.started,
            "records": [json.loads(r.to_json()) for r in self.records],
        }
        write_json(self.dir / f"{self.name}.json", payload)
        return payload


# ===================== sympeigpen/experiments/beta_scan.py =====================


import argparse




BETA_FAMILIES = ("dense", "sparse", "lowrank")
BETA_METHODS = ("lbfgs", "tnc", "bb")


def run_beta_scan(*, n: int = 200, p: int = 10, seed: int = 42, outdir: str = "results",
        settings: Settings | None = None, time_limit: float | None = None) -> Results:
    """Iteration counts for six penalty values and three matrix families."""
    settings = settings or Settings(seed=seed)
    results = Results(outdir, "beta_scan")

    for family in BETA_FAMILIES:
        problem = make_problem(family, n, p, seed=seed)
        ref = compute_reference(problem, seed=seed)
        d_p = float(ref.d[-1])
        # Column grid of Tables 3--5: 1.0001 d_p, beta_sug, 2/5/10/100 beta_sug.
        beta_sug = problem.beta_sug
        betas = [PENALTY_MULTIPLIERS[0] * d_p, beta_sug, 2.0 * beta_sug,
                 5.0 * beta_sug, 10.0 * beta_sug, 100.0 * beta_sug]
        headings = ["$1.0001d_p$", "$\\beta_{sug}$", "$2\\beta_{sug}$",
                    "$5\\beta_{sug}$", "$10\\beta_{sug}$", "$100\\beta_{sug}$"]
        assert len(betas) == len(headings), (len(betas), len(headings))
        rows, csv_rows = [], []
        for method in BETA_METHODS:
            counts, times = [], []
            for beta in betas:
                rec = run_method(method, problem, beta, ref, settings,
                                 time_limit=time_limit)
                results.add(rec)
                counts.append(str(rec.iters) if rec.status != "failed" else "--")
                times.append(rec.seconds)
            rows.append([_beta_label(method)] + counts)
            csv_rows.append({"family": family, "method": method, "n": n, "p": p,
                             "beta_values": [float(b) for b in betas],
                             "iters": counts, "seconds": times})
        tex = latex_table(
            ["$\\beta$"] + headings, rows,
            caption=f"Iteration counts for {family} $A$, $n={n}$, $p={p}$.",
            label=f"tab:beta-{family}",
        )
        (results.dir / f"table_beta_{family}.tex").write_text(tex + "\n", encoding="utf-8")
        write_csv(results.dir / f"beta_scan_{family}.csv", csv_rows)
        print(f"[beta-scan] {family}: done ({len(rows)} methods x {len(betas)} penalties)")

    results.dump()
    return results


def _beta_label(method: str) -> str:
    return {"lbfgs": "L-BFGS-B", "tnc": "TNC", "bb": "SympEigPen-B"}[method]




# ===================== sympeigpen/experiments/ablation.py =====================


import argparse




ABLATION_FAMILIES = ("dense", "sparse", "lowrank")
POLICIES = (("fixed", "Fixed"), ("geometric", "Geometric"), ("adaptive", "SRR adaptive"))


def _ablation_row(rec, counters=("iters", "matvecs", "f_evals", "g_evals")) -> list[str]:
    return [f"{rec.seconds:.3f}"] + [str(rec.counters.get(k, 0)) for k in counters] + \
           [f"${rec.R:.2e}$"]


COUNTERS_A = ("iters", "matvecs", "f_evals", "g_evals", "srr")
COUNTERS_B = ("iters", "matvecs", "f_evals", "g_evals")


def run_ablation(*, n: int = 200, p: int = 10, seed: int = 42, outdir: str = "results",
        settings: Settings | None = None, time_limit: float | None = None) -> Results:
    settings = settings or Settings(seed=seed)
    results = Results(outdir, "ablation")

    # ---- (a) penalty update policies -------------------------------------
    rows_a, csv_a = [], []
    for family in ABLATION_FAMILIES:
        problem = make_problem(family, n, p, seed=seed)
        ref = compute_reference(problem, seed=seed)
        rows_a.append([f"\\multicolumn{{8}}{{c}}{{{family.capitalize()}: $n={n}$, $p={p}$}}"])
        best = None
        for key, label in POLICIES:
            rec = run_method("sympeigpen", problem, problem.beta_sug,
                             ref, settings, policy=key, time_limit=time_limit)
            results.add(rec)
            row = [label] + _ablation_row(rec, COUNTERS_A)
            csv_a.append({"family": family, "policy": key, "seconds": rec.seconds,
                          **rec.counters, "R": rec.R, "status": rec.status})
            rows_a.append(row)
            if best is None or rec.seconds < best.seconds:
                best = rec
        # bold the shortest time among the runs that reached the tolerance
        for row in rows_a[-len(POLICIES):]:
            if row[1] == f"{best.seconds:.3f}":
                row[1] = f"\\textbf{{{row[1]}}}"
        rows_a.append(["\\hline"])

    header_a = ["Penalty update", "Time (s)", "Iter.", "$N_A$", "$N_f$", "$N_g$",
                "$N_{\\mathrm{SRR}}$", "$\\mathcal R$"]
    tex_a = latex_table(header_a, [r for r in rows_a if r[0] != "\\hline"],
                        caption="Comparing penalty updates within Algorithm 2.",
                        label="tab:ablation-penalty", align="lrrrrrrr")
    (results.dir / "table_ablation_penalty.tex").write_text(tex_a + "\n", encoding="utf-8")
    write_csv(results.dir / "ablation_penalty.csv", csv_a)

    # ---- (b) GD versus SympEigPen-B --------------------------------------
    rows_b, csv_b = [], []
    for family in ABLATION_FAMILIES:
        problem = make_problem(family, n, p, seed=seed)
        ref = compute_reference(problem, seed=seed)
        rows_b.append([f"\\multicolumn{{7}}{{c}}{{{family.capitalize()}: $n={n}$, $p={p}$}}"])
        times = {}
        for method, label in (("gd", "GD"), ("bb", "SympEigPen-B")):
            rec = run_method(method, problem, problem.beta_sug, ref, settings,
                             time_limit=time_limit)
            results.add(rec)
            times[label] = rec.seconds
            rows_b.append([label] + _ablation_row(rec, COUNTERS_B))
            csv_b.append({"family": family, "method": method, "seconds": rec.seconds,
                          **rec.counters, "R": rec.R, "status": rec.status})
        best_label = min(times, key=times.get)
        for row in rows_b[-2:]:
            if row[0] == best_label:
                row[1] = f"\\textbf{{{row[1]}}}"
        rows_b.append(["\\hline"])

    header_b = ["Method", "Time (s)", "Iter.", "$N_A$", "$N_f$", "$N_g$", "$\\mathcal R$"]
    tex_b = latex_table(header_b, [r for r in rows_b if r[0] != "\\hline"],
                        caption="Comparing GD with SympEigPen-B at the same fixed penalty.",
                        label="tab:ablation-direction", align="lrrrrrr")
    (results.dir / "table_ablation_direction.tex").write_text(tex_b + "\n", encoding="utf-8")
    write_csv(results.dir / "ablation_direction.csv", csv_b)

    results.dump()
    return results




# ===================== sympeigpen/experiments/application.py =====================


import argparse




#: (grid, k0) combinations of Table 9.
INSTANCES = ((10, 0.1), (10, 0.5), (20, 0.1), (20, 0.5))
APPLICATION_METHODS = (("rm", "RM"), ("lbfgs", "TPM--L-BFGS"), ("tnc", "TPM--TNC"),
           ("sympeigpen", "SympEigPen"))


def run_application(*, instances=INSTANCES, p: int = 10, seed: int = 42, outdir: str = "results",
        settings: Settings | None = None, time_limit: float | None = None) -> Results:
    settings = settings or Settings(seed=seed)
    results = Results(outdir, "application")
    rows, csv_rows = [], []

    for grid, k0 in instances:
        problem = lattice_spd(grid, p, k0=k0, kappa=1.0, seed=seed)
        ref = compute_reference(problem, seed=seed)
        n = problem.n
        rows.append([f"\\multicolumn{{7}}{{c}}{{{grid}$\\times${grid} lattice, "
                     f"$n={n}$, $p={p}$, $k_0={k0}$}}"])
        times = {}
        for method, label in APPLICATION_METHODS:
            rec = run_method(method, problem, problem.beta_sug, ref, settings,
                             time_limit=time_limit)
            results.add(rec)
            times[label] = rec.seconds
            rows.append([label, f"{rec.seconds:.3f}", str(rec.iters),
                         str(rec.counters.get("matvecs", 0)),
                         f"${rec.R:.2e}$", _application_fmt(rec.Delta), _application_fmt(rec.E)])
            csv_rows.append({"grid": grid, "k0": k0, "n": n, "p": p, "method": method,
                             "seconds": rec.seconds, "iters": rec.iters,
                             **rec.counters, "R": rec.R, "Delta": rec.Delta, "E": rec.E})
        best = min(times, key=times.get)
        for row in rows[-len(APPLICATION_METHODS):]:
            if row[0] == best:
                row[1] = f"\\textbf{{{row[1]}}}"
        rows.append(["\\hline"])
        print(f"[application] {grid}x{grid} k0={k0}: done")

    header = ["Method", "Time (s)", "Iter.", "$N_A$", "$\\mathcal R$",
              "$\\Delta$", "$\\mathcal E$"]
    tex = latex_table(header, [r for r in rows if r[0] != "\\hline"],
                      caption="Computing the lowest normal-mode frequencies of "
                              "disordered spring--mass lattices.",
                      label="tab:application-lattice", align="lrrrrrr")
    (results.dir / "table_application.tex").write_text(tex + "\n", encoding="utf-8")
    write_csv(results.dir / "application.csv", csv_rows)
    results.dump()
    return results


def _application_fmt(x) -> str:
    if x is None:
        return "--"
    return f"${x:.2e}$"




# ===================== sympeigpen/experiments/convergence.py =====================


import argparse




CONVERGENCE_FAMILIES = ("dense", "sparse", "lowrank")
PANELS = ((200, 10), (200, 50), (200, 100), (400, 10), (400, 50), (400, 100))
CONVERGENCE_METHODS = ("rm", "lbfgs", "tnc", "sympeigpen")


def run_convergence(*, panels=PANELS, families=CONVERGENCE_FAMILIES, seed: int = 42, outdir: str = "results",
        settings: Settings | None = None, time_limit: float | None = None,
        plot: bool = True) -> Results:
    """Convergence histories for the four methods of Figures 1--3."""
    settings = settings or Settings(seed=seed)
    results = Results(outdir, "convergence")
    histories: dict = {}

    for family in families:
        for n, p in panels:
            problem = make_problem(family, n, p, seed=seed)
            ref = compute_reference(problem, seed=seed)
            for method in CONVERGENCE_METHODS:
                rec = run_method(method, problem, problem.beta_sug, ref, settings,
                                 record=True, time_limit=time_limit)
                results.add(rec)
                histories[(n, p, method)] = subspace_history(rec, ref)
                print(f"[convergence] {family} n={n} p={p} {method:12s} "
                      f"status={rec.status:12s} t={rec.seconds:7.2f}s E={rec.E:.2e}")
        if plot:

            outfile = results.dir / f"convergence_{family}.png"
            plot_convergence(histories, family=family, panels=list(panels), outfile=outfile)
            print(f"[convergence] figure written to {outfile}")
        write_csv(results.dir / f"convergence_{family}.csv",
                  [{"family": family, "n": n, "p": p, "method": m,
                    "seconds": t, "E": e}
                   for (n, p, m), pts in histories.items() if True
                   for t, e in pts])

    results.dump()
    return results




# ===================== sympeigpen/experiments/scaling.py =====================


import argparse

import numpy as np




SIZES = {
    "dense": (200, 400, 800, 1600, 3200, 6400, 12800),
    "sparse": (200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200),
    "lowrank": (200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200),
}

#: Sizes that fit in 16 GB / a few hours on a laptop.
SIZES_SMALL = {
    "dense": (200, 400, 800, 1600, 3200),
    "sparse": (200, 400, 800, 1600, 3200, 6400, 12800, 25600),
    "lowrank": (200, 400, 800, 1600, 3200, 6400, 12800, 25600),
}
SCALING_METHODS = ("eigs", "rm", "lbfgs", "tnc", "sympeigpen")


def run_scaling(*, sizes: dict | None = None, p: int = 10, seed: int = 42,
        outdir: str = "results", settings: Settings | None = None,
        time_limit: float | None = None) -> Results:
    sizes = SIZES if sizes is None else sizes
    settings = settings or Settings(seed=seed)
    results = Results(outdir, "scaling")
    header = ["$n$"]
    for method in SCALING_METHODS:
        tag = {"eigs": "eigs", "rm": "RM", "lbfgs": "LBFGS", "tnc": "TNC",
               "sympeigpen": "BB"}[method]
        header.append(f"$t_{{\\text{{{tag}}}}}$")
        if method != "eigs":
            header += [f"$\\mathcal{{E}}_{{\\text{{{tag}}}}}$",
                       f"$\\mathcal{{R}}_{{\\text{{{tag}}}}}$"]
    rows, csv_rows = [], []

    for family, ns in sizes.items():
        rows.append([f"\\multicolumn{{{len(header)}}}{{|c|}}{{{family.capitalize()} $A$}}"])
        for n in ns:
            problem = make_problem(family, n, p, seed=seed)
            ref = compute_reference(problem, seed=seed, route="direct")
            row_records = []
            for method in SCALING_METHODS:
                rec = run_method(method, problem, problem.beta_sug, ref, settings,
                                 time_limit=time_limit)
                results.add(rec)
                row_records.append(rec)
            if not ref.valid:
                _scaling_fallback_reference(row_records, p)
            row = [str(n)]
            for method, rec in zip(SCALING_METHODS, row_records):
                row.append(f"{rec.seconds:.2f}s")
                if method != "eigs":
                    row += [fmt(rec.E), fmt(rec.R)]
            rows.append(row)
            for rec in row_records:
                csv_rows.append({"family": family, "n": n, "p": p,
                                 "method": rec.method, "seconds": rec.seconds,
                                 "E": rec.E, "R": rec.R, "status": rec.status,
                                 "iters": rec.iters,
                                 "reference": ref.method if ref.valid
                                 else "best-run_scaling"})
            print(f"[scaling] {family:8s} n={n:6d}: " + " ".join(row[1:]), flush=True)
            write_csv(results.dir / "scaling.csv", csv_rows)
            results.dump()
            _scaling_write_table(rows, header, results, p)

    _scaling_write_table(rows, header, results, p)
    write_csv(results.dir / "scaling.csv", csv_rows)
    results.dump()
    return results


def _scaling_fallback_reference(records, p):
    """Use the most accurate run of a row as its reference subspace.

    Used when no validated reference is available; the reference is chosen by
    the smallest residue, and the row is flagged as
    ``reference="best-run_scaling"`` in the CSV.
    """

    candidates = [r for r in records
                  if r.solution is not None and r.status != "failed"
                  and np.isfinite(r.R)]
    if not candidates:
        return
    best = min(candidates, key=lambda r: r.R)
    for rec in records:
        if rec.solution is None or not rec.D:
            continue
        rec.E = subspace_error(rec.solution, best.solution)
        rec.Delta = relative_eigenvalue_error(np.array(rec.D), np.array(best.D)[:p])


def _scaling_write_table(rows, header, results, p):
    tex = latex_table(
        header, rows,
        caption=("Wall-clock time, Golub--Werman subspace errors and residues for "
                 f"three types of $A$ (varying $n$, $p={p}$)."),
        label="tab:time-err-res", align="r" + "r" * (len(header) - 1), small=True,
    )
    (results.dir / "table_scaling.tex").write_text(tex + "\n", encoding="utf-8")




# ===================== solver namespace aliases (runner.py uses them) =====================

class _Namespace:
    def __init__(self, **kw):
        self.__dict__.update(kw)


bb = _Namespace(sympeigpen_b=sympeigpen_b, sympeigpen=sympeigpen, bb_step=bb_step)
gd = _Namespace(gradient_descent=gradient_descent)
riemannian = _Namespace(riemannian_gradient=riemannian_gradient)
scipy_solvers = _Namespace(eigs_reference=eigs_reference, lbfgsb=lbfgsb, tnc=tnc)



# ===================== command-line entry =====================

def _demo(family="sparse", n=100, p=5, seed=42, time_limit=120.0):
    settings = Settings(seed=seed)
    problem = make_problem(family, n, p, seed=seed)
    ref = compute_reference(problem, seed=seed)
    dp = f"{ref.d[-1]:.4g}" if ref.valid else "--"
    print(f"problem: {problem.name}  2n={problem.dim}  p={problem.p}  "
          f"beta_sug={problem.beta_sug:.4g}  d_p={dp}")
    print(f"{'method':12s} {'status':14s} {'iters':>7s} {'time[s]':>9s} "
          f"{'R':>10s} {'E':>10s} {'Delta':>10s}")
    for method in METHODS:
        rec = run_method(method, problem, problem.beta_sug, ref, settings,
                         time_limit=time_limit)
        e = "None" if rec.E is None else f"{rec.E:.2e}"
        d = "None" if rec.Delta is None else f"{rec.Delta:.2e}"
        print(f"{rec.label:12s} {rec.status:14s} {rec.iters:7d} "
              f"{rec.seconds:9.3f} {rec.R:10.2e} {e:>10s} {d:>10s}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(prog="sympeigpen.py",
                                description="SympEigPen numerical experiments")
    p.add_argument("command", choices=["demo","beta-scan","ablation","application",
                                       "convergence","scaling","all"])
    p.add_argument("--family", default="sparse", choices=["dense","sparse","lowrank"])
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--p", type=int, default=5)
    p.add_argument("--out", default="results")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true", help="tiny sizes (smoke test)")
    p.add_argument("--laptop", action="store_true",
                   help="scaling: sizes that fit in 16 GB")
    p.add_argument("--time-limit", type=float, default=3600.0)
    a = p.parse_args(argv)

    if a.command == "demo":
        _demo(a.family, a.n, a.p, a.seed, a.time_limit)
        return 0

    tl = a.time_limit
    jobs = (["beta-scan","ablation","application","convergence","scaling"]
            if a.command == "all" else [a.command])

    for job in jobs:
        print(f"\n=== {job} ===", flush=True)
        if job == "beta-scan":
            if a.quick: run_beta_scan(n=80, p=5, seed=a.seed, outdir=a.out, time_limit=tl)
            else:       run_beta_scan(n=200, p=10, seed=a.seed, outdir=a.out, time_limit=tl)
        elif job == "ablation":
            if a.quick: run_ablation(n=80, p=5, seed=a.seed, outdir=a.out, time_limit=tl)
            else:       run_ablation(n=200, p=10, seed=a.seed, outdir=a.out, time_limit=tl)
        elif job == "application":
            if a.quick: run_application(instances=((4,0.1),(6,0.5)), p=5, seed=a.seed, outdir=a.out, time_limit=tl)
            else:       run_application(seed=a.seed, outdir=a.out, time_limit=tl)
        elif job == "convergence":
            if a.quick: run_convergence(panels=((60,5),(60,10),(80,5),(80,10),(100,5),(100,10)),
                                        seed=a.seed, outdir=a.out, time_limit=tl)
            else:       run_convergence(seed=a.seed, outdir=a.out, time_limit=tl)
        elif job == "scaling":
            if a.quick: sizes = {f: (60, 100, 140) for f in SIZES}
            elif a.laptop: sizes = SIZES_SMALL
            else: sizes = SIZES
            run_scaling(sizes=sizes, p=5 if a.quick else 10, seed=a.seed,
                        outdir=a.out, time_limit=tl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
