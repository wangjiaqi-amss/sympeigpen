"""
Numerical experiments for the symplectic eigenvalue problem of SPD matrices.

Solves the symplectic eigenvalue problem of a symmetric positive definite
matrix A via the Trace-Penalty Model (TPM) with an enhanced BB method
(SympEigPen), and compares against Riemannian optimization, L-BFGS, and TNC.

Author: Jiaqi Wang (LSEC, AMSS), Nachuan Xiao (SDS, CUHK-SZ), Xin Liu (LSEC, AMSS)
"""

import os
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import scipy.linalg as la  # noqa: E402
from scipy.linalg import eigh, expm, schur, sqrtm  # noqa: E402
from scipy.linalg import solve_lyapunov as lyap  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.sparse import eye, lil_matrix, random  # noqa: E402
from scipy.sparse.linalg import eigs  # noqa: E402


# ---------------------------------------------------------------------------
# Global configuration
# ---------------------------------------------------------------------------

EP = 0.0          # Adaptive precision threshold for recording
WALLT0 = 0.0      # Wall-clock reference time
WALLT1 = 0.0      # Accumulated time in compute_subdis

np.random.seed(42)
_eigs_rng = np.random.default_rng(42)  # Seeded RNG for ARPACK (eigs)

# Per-method wall-clock time limit (1 hour = 3600 seconds)
_TIME_LIMIT = 3600
_method_t0 = 0.0       # Start time for callback-based time checks
_last_x = [None]       # Last iterate tracked by scipy.minimize callback
_method_state = {'timeout': False}  # Per-method timeout status


class _TimeLimitExceeded(Exception):
    """Raised when a method exceeds the per-method time limit."""
    pass


def get_process_cpu_time():
    """Return the current wall-clock time in seconds."""
    return time.time()


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def Phi(M):
    """Symmetric part of M: (M + M^T) / 2."""
    return 0.5 * (M + M.T)


def Psi(M):
    """Skew-symmetric part of M: (M - M^T) / 2."""
    return 0.5 * (M - M.T)


def iprod(x, y):
    """Frobenius inner product <x, y> = Re(sum(x * y))."""
    return np.real(np.sum(x * y))


def sparse_Jn(size):
    """
    Construct the symplectic matrix J_{2*size} as a sparse CSR matrix.

    J = [[ 0,  I],
         [-I,  0]]
    """
    J = lil_matrix((2 * size, 2 * size))
    for i in range(size):
        J[i, i + size] = 1.0
        J[i + size, i] = -1.0
    return J.tocsr()


def JnX(X):
    """
    Compute J_{2n} @ X without explicit matrix multiplication.

    For X of shape (2n, *), returns [X[n:, :]; -X[:n, :]].
    """
    n = X.shape[0] // 2
    return np.vstack([X[n:, :], -X[:n, :]])


# ---------------------------------------------------------------------------
# Batch mode: run all dimensions and generate LaTeX table
# ---------------------------------------------------------------------------
#
# Usage:
#   python sympeigpen_fixed.py batch           # run all three types
#   python sympeigpen_fixed.py batch d          # dense only
#   python sympeigpen_fixed.py batch s          # sparse only
#   python sympeigpen_fixed.py batch slr        # sparse+low-rank only
#
# Results are cached in batch_results.json (resumable).
# LaTeX table is written to table_time_err_res.tex.
# ---------------------------------------------------------------------------

if len(sys.argv) > 1 and sys.argv[1] == 'batch':
    import subprocess
    import json
    import re as _re
    import os.path as _opath

    _SCRIPT = _opath.abspath(__file__)

    # Dimension configurations (p=10, auto beta)
    _BATCH = {
        'd':   [200, 400, 800, 1600, 3200, 6400, 12800],
        's':   [200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200],
        'slr': [200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200],
    }
    _P = 10
    _BETA = -1

    # Optional filter
    _flt = sys.argv[2] if len(sys.argv) > 2 else None
    if _flt and _flt in _BATCH:
        _BATCH = {_flt: _BATCH[_flt]}

    _RFILE = 'batch_results.json'
    _results = {}
    if _opath.exists(_RFILE):
        with open(_RFILE) as _f:
            _results = json.load(_f)

    def _fmt_t(t):
        """Format wall-clock time."""
        return f'{t:.2f}s' if t is not None else '--'

    def _fmt_s(x):
        """Format scientific notation (strip leading zero in exponent)."""
        if x is None:
            return '--'
        s = f'{x:.2e}'
        return s.replace('e-0', 'e-').replace('e+0', 'e+')

    def _parse(out):
        """Parse stdout of a single experiment run."""
        r = {}
        m = _re.search(r'wall clock time: ([\d.]+) second', out)
        r['t_eigs'] = float(m.group(1)) if m else None
        r['eigs_ok'] = (r['t_eigs'] is not None
                        and 'eigs failed' not in out)
        for meth in ['RM', 'LBFGS', 'TNC', 'BB']:
            m = _re.search(rf'wall-clock time of {meth} = (\S+)', out)
            try:
                r[f't_{meth}'] = float(m.group(1)) if m else None
            except ValueError:
                r[f't_{meth}'] = None
            if r['eigs_ok']:
                m = _re.search(rf'SubDis-{meth} = (\S+)', out)
                try:
                    r[f'E_{meth}'] = float(m.group(1)) if m else None
                except ValueError:
                    r[f'E_{meth}'] = None
            else:
                r[f'E_{meth}'] = None
            m = _re.search(rf'Residue-{meth} = (\S+)', out)
            try:
                r[f'R_{meth}'] = float(m.group(1)) if m else None
            except ValueError:
                r[f'R_{meth}'] = None
        return r

    def _run(n_val, test_type):
        """Run a single experiment via subprocess."""
        cmd = [sys.executable, _SCRIPT, str(n_val), str(_P), str(_BETA),
               test_type, 'on', 'on', 'off']
        print(f'\n{"=" * 60}')
        print(f'  test={test_type}  n={n_val}  p={_P}')
        print(f'{"=" * 60}')
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=18000)
            if proc.returncode != 0:
                print(f'  ERROR (exit {proc.returncode})')
                print(proc.stderr[-300:])
            return _parse(proc.stdout)
        except subprocess.TimeoutExpired:
            print('  TIMEOUT')
            return {}

    # Run all experiments (skip cached)
    for _test, _nlist in _BATCH.items():
        for _n in _nlist:
            _key = f'{_test}_{_n}'
            if _key in _results and _results[_key]:
                print(f'  Skipping {_key} (cached)')
                continue
            _r = _run(_n, _test)
            _results[_key] = _r
            with open(_RFILE, 'w') as _f:
                json.dump(_results, _f, indent=2)

    # Generate LaTeX table
    _secs = [('d', 'Dense $A$'), ('s', 'Sparse $A$'),
             ('slr', 'Sparse-add-low-rank $A$')]
    _secs = [(t, title) for t, title in _secs if t in _BATCH]
    _mths = ['RM', 'LBFGS', 'TNC', 'BB']

    _L = []
    _L.append(r'\begin{table}[htbp!]')
    _L.append(r'\centering')
    _L.append(r'\resizebox{\linewidth}{!}{')
    _L.append(r'\begin{tabular}{|c|c|ccc|ccc|ccc|ccc|}')
    _L.append(r'\hline')

    for _si, (_tt, _title) in enumerate(_secs):
        _L.append(r'\multicolumn{14}{|c|}{' + _title + r'}\\')
        _L.append(r'\hline')
        _hdr = r'$n$ & $t_{\text{eigs}}$'
        for _m in _mths:
            _hdr += r'& $t_{\text{' + _m + r'}}$'
            _hdr += r'& $\mathcal{E}_{\text{' + _m + r'}}$'
            _hdr += r'& $\mathcal{R}_{\text{' + _m + r'}}$'
        _hdr += r'\\'
        _L.append(_hdr)
        _L.append(r'\hline')

        for _n in _BATCH.get(_tt, []):
            _r = _results.get(f'{_tt}_{_n}', {})
            _row = str(_n)
            _row += '&' + _fmt_t(_r.get('t_eigs'))
            for _m in _mths:
                _row += '&' + _fmt_t(_r.get(f't_{_m}'))
                _row += '&' + _fmt_s(_r.get(f'E_{_m}'))
                _row += '&' + _fmt_s(_r.get(f'R_{_m}'))
            _row += r'\\'
            _L.append(_row)

        if _si < len(_secs) - 1:
            _L.append(r'\hline')

    _L.append(r'\hline')
    _L.append(r'\end{tabular}')
    _L.append(r'}')
    _L.append(r'\caption{Wall-clock time, Golub-Werman subspace errors '
              r'and residues for three types of $A$ '
              r'(varying $n$, $p=10$).}')
    _L.append(r'\label{tab:time-err-res}')
    _L.append(r'\end{table}')

    _table = '\n'.join(_L)
    print('\n' + _table)
    with open('table_time_err_res.tex', 'w') as _f:
        _f.write(_table + '\n')
    print('\nTable saved to table_time_err_res.tex')
    sys.exit(0)


# ---------------------------------------------------------------------------
# Problem setup
# ---------------------------------------------------------------------------

n = int(sys.argv[1])
p = int(sys.argv[2])
beta = float(sys.argv[3])
test = sys.argv[4]       # 'd' dense, 's' sparse, 'slr' sparse+low-rank
testeigs = sys.argv[5]   # 'on'/'off': reference via eig
testrm = sys.argv[6]     # 'on'/'off': Riemannian method
testrec = sys.argv[7]    # 'on'/'off': record convergence history

nn = 2 * n
pp = 2 * p

# Initial random matrix (overwritten if testeigs == 'on')
S0 = np.random.randn(nn, pp)

if test == 'd':
    # Dense SPD matrix with eigenvalues in [1, n]
    A = np.random.randn(nn, nn)
    A = Phi(A)
    lam1, _ = eigs(A, k=1, which='SR', rng=_eigs_rng)
    lam2, _ = eigs(A, k=1, which='LR', rng=_eigs_rng)
    A -= np.real(lam1[0]) * np.eye(nn)
    A = A / np.real(lam2[0] - lam1[0])
    A = (n - 1.0) * A
    A += 1.0 * np.eye(nn)

elif test == 's':
    # Sparse SPD matrix with eigenvalues in [1, n]
    A = random(nn, nn, density=10.0 / n, format='csr')
    A = A.T + A
    lam1, _ = eigs(A, k=1, which='SR', rng=_eigs_rng)
    lam2, _ = eigs(A, k=1, which='LR', rng=_eigs_rng)
    A -= np.real(lam1[0]) * eye(nn, format='csr')
    A = A / np.real(lam2[0] - lam1[0])
    A = (n - 1.0) * A
    A += 1.0 * eye(nn, format='csr')

elif test == 'slr':
    # Sparse + low-rank SPD matrix with eigenvalues in [1, n]
    B = random(nn, nn, density=10.0 / n, format='csr')
    B = B.T + B
    B = B / np.linalg.norm(B.toarray(), 2)
    lam, _ = eigs(B, k=1, which='SR', rng=_eigs_rng)
    B += np.abs(lam[0]) * eye(nn, format='csr')
    B = (n - 1.0) * B
    B += 1.0 * eye(nn, format='csr')
    C = np.random.randn(nn, 10)
    C = np.sqrt(n) * C / np.sqrt(np.linalg.norm(C @ C.T, 2))
    A = B + C @ C.T

# Symplectic structure matrices
Jn = sparse_Jn(n)
Jp = sparse_Jn(p).toarray()

# Reference solution: canonical symplectic basis
X_ref = np.zeros((nn, pp))
for i in range(p):
    X_ref[i, i] = 1.0
    X_ref[n + i, p + i] = 1.0

# Default beta if not provided
if beta < 0.0:
    if test == 's':
        beta = np.trace(A.toarray()) / (n - p + 1)
    else:
        beta = np.trace(A) / (n - p + 1)
    print(f"\nbeta = {beta}")

beta0 = beta  # Save for resetting between methods


# ---------------------------------------------------------------------------
# Matrix-vector product with A
# ---------------------------------------------------------------------------

def dotA(X):
    """Compute A @ X, dispatching on the matrix storage type."""
    if test == 'd':
        return A @ X
    elif test == 's':
        return A * X              # sparse @ dense
    elif test == 'slr':
        return B * X + C @ (C.T @ X)


# ---------------------------------------------------------------------------
# Objective function and gradient (Trace-Penalty Model)
# ---------------------------------------------------------------------------

def obj_fg(x):
    """
    Evaluate the TPM objective and its gradient.

    f(X)   = 0.5 * <X, AX> + 0.25 * beta * ||Psi(X^T J X) - Jp||_F^2
    grad   = AX - beta * JX @ (Psi(X^T J X) - Jp)
    """
    X = np.reshape(x, (nn, pp))
    AX = dotA(X)
    JX = JnX(X)
    XJX = Psi(X.T @ JX)
    XJXJ = XJX - Jp
    fval = 0.5 * np.sum(X * AX) + 0.25 * beta * iprod(XJXJ, XJXJ)
    grad = (AX - beta * JX @ XJXJ).flatten()
    return fval, grad


def obj_fun(x):
    """Evaluate the TPM objective (function value only)."""
    X = np.reshape(x, (nn, pp))
    AX = dotA(X)
    JX = JnX(X)
    XJX = Psi(X.T @ JX)
    return (0.5 * np.sum(X * AX)
            + 0.25 * beta * np.linalg.norm(XJX - Jp, 'fro') ** 2)


def obj_grad(x):
    """Evaluate the TPM gradient (vector form)."""
    X = np.reshape(x, (nn, pp))
    JX = JnX(X)
    XJX = Psi(X.T @ JX)
    AX = dotA(X)
    G = AX - beta * JX @ (XJX - Jp)
    return G.flatten()


def obj_fun_grad(X):
    """
    Evaluate the simple quadratic objective and gradient (for spopt).

    f(X) = 0.5 * <X, AX>,  grad = AX
    """
    AX = dotA(X)
    return 0.5 * iprod(X, AX), AX


# ---------------------------------------------------------------------------
# Residual and subspace distance
# ---------------------------------------------------------------------------

def compute_residue(X, D):
    """Relative residual of the symplectic eigenvalue equation."""
    return (np.linalg.norm(A @ X + JnX(X) @ JnX(np.diag(D)), 'fro')
            / max(1.0, np.linalg.norm(A @ X, 'fro')))


def compute_subdis(S1, S2):
    """
    Golub-Werman subspace distance between column spaces of S1 and S2.

    ||P1 - P2||_F  where  Pi = Si (Si^T Si)^{-1} Si^T.
    """
    global WALLT1
    t0 = get_process_cpu_time()
    P1 = S1 @ np.linalg.inv(Phi(S1.T @ S1)) @ S1.T
    P2 = S2 @ np.linalg.inv(Phi(S2.T @ S2)) @ S2.T
    res = np.linalg.norm(P1 - P2, 'fro')
    t1 = get_process_cpu_time()
    WALLT1 += t1 - t0
    return res


# ---------------------------------------------------------------------------
# Williamson diagonalization
# ---------------------------------------------------------------------------

def williamsondiag(will_A):
    """
    Compute the Williamson diagonal form of an SPD matrix.

    Returns symplectic eigenvalues D and symplectic matrix S such that
    S^T A S = diag(D, D),  D = diag(d_1, ..., d_n),  d_1 <= ... <= d_n.

    Parameters
    ----------
    will_A : ndarray
        Symmetric positive definite matrix of even dimension.

    Returns
    -------
    will_D : ndarray
        Symplectic eigenvalues in increasing order.
    will_S : ndarray
        Symplectic diagonalizing matrix.
    """
    will_A = np.array(will_A, dtype=float)
    if will_A.ndim != 2 or will_A.shape[0] != will_A.shape[1]:
        raise ValueError('will_A must be a square matrix')
    if will_A.shape[0] % 2 != 0:
        raise ValueError('will_A must be even dimensional')

    try:
        np.linalg.cholesky(will_A)
    except np.linalg.LinAlgError:
        raise ValueError('will_A is not symmetric positive definite')

    will_n = will_A.shape[0] // 2
    will_sqA = sqrtm(will_A)

    # J @ sqrt(A) rearranged into block form
    will_JsqA = np.block([
        [will_sqA[will_n:, :will_n], will_sqA[will_n:, will_n:]],
        [-will_sqA[:will_n, :will_n], -will_sqA[:will_n, will_n:]]
    ])

    # Skew-symmetric matrix whose eigenvalues are +/- i * d_j
    will_B = will_sqA.T @ will_JsqA
    will_B = 0.5 * (will_B - will_B.T)

    # Real Schur decomposition: 2x2 blocks encode eigenvalue pairs
    will_T, will_U = schur(will_B)

    will_eigvals = np.zeros(will_n)
    will_esign = np.zeros(will_n)
    for will_j in range(will_n):
        if will_T[2 * will_j, 2 * will_j + 1] < 0:
            will_esign[will_j] = -1
        will_eigvals[will_j] = abs(will_T[2 * will_j, 2 * will_j + 1])

    # Sort symplectic eigenvalues in increasing order
    will_Ind = np.argsort(will_eigvals)
    will_esign = will_esign[will_Ind]

    # Build G from sorted Schur vectors
    will_G = np.zeros((2 * will_n, 2 * will_n))
    for will_j in range(will_n):
        will_G[:, [2 * will_j, 2 * will_j + 1]] = np.real(
            will_U[:, [2 * will_Ind[will_j], 2 * will_Ind[will_j] + 1]])

    # Twist blocks with negative off-diagonal to ensure canonical form
    for will_j in range(will_n):
        if will_esign[will_j] < 0:
            will_G[:, [2 * will_j, 2 * will_j + 1]] = \
                will_G[:, [2 * will_j + 1, 2 * will_j]]

    # Perfect shuffle: interleave columns to form Q
    will_Q = np.zeros((2 * will_n, 2 * will_n))
    for will_j in range(will_n):
        will_Q[:, will_j] = will_G[:, 2 * will_j]
        will_Q[:, will_n + will_j] = will_G[:, 2 * will_j + 1]

    will_D = np.sort(will_eigvals)
    will_sqD = 1.0 / np.sqrt(will_D)

    # Construct symplectic diagonalizing matrix S
    will_S = (-will_JsqA @ will_Q) @ np.block([
        [np.zeros((will_n, will_n)), -np.diag(will_sqD)],
        [np.diag(will_sqD), np.zeros((will_n, will_n))]
    ])

    return will_D, will_S


# ---------------------------------------------------------------------------
# Symplectic orthogonalization
# ---------------------------------------------------------------------------

def symorth(X):
    """
    Symplectically orthogonalize the columns of X.

    Given X in R^{2n x 2k}, compute S such that S^T J_{2n} S = J_{2k}.

    Returns
    -------
    S : ndarray
        Symplectically orthogonalized matrix.
    D : ndarray
        Singular values (interleaved for symplectic pairing).
    T : ndarray
        Transformation matrix with S = X @ T @ diag(1/D).
    """
    nn, kk = X.shape
    n = nn // 2
    k = kk // 2
    Jn = sparse_Jn(n).toarray()

    XJX = Psi(X.T @ Jn @ X)

    # Eigen decomposition of the symmetric matrix -XJX^2
    D, T = eigh(Phi(-XJX @ XJX))
    D = np.sqrt(np.sqrt(np.abs(D)))

    # Sort and interleave for symplectic pairing
    ID0 = np.argsort(D)
    ID = np.array([2 * i for i in range(k)] + [2 * i + 1 for i in range(k)])
    D = D[ID0]
    T = T[:, ID0]
    D = D[ID]
    T = T[:, ID]

    S = X @ T @ np.diag(1.0 / D)

    # Fix column signs to ensure S^T J S = J_{2k}
    SJS = Psi(S.T @ Jn @ S)
    swap = [i for i in range(k) if SJS[k + i, i] > 0.5]
    for i in swap:
        S[:, [i, k + i]] = S[:, [k + i, i]]
        T[:, [i, k + i]] = T[:, [k + i, i]]

    return S, D, T


# ---------------------------------------------------------------------------
# Symplectic rank reduction
# ---------------------------------------------------------------------------

def SRR(X):
    """
    Symplectic rank reduction: project X onto the symplectic Stiefel manifold.

    Returns
    -------
    Y : ndarray
        Symplectically orthogonalized and Williamson-diagonalized matrix.
    D : ndarray
        Doubled symplectic eigenvalues [d_1, ..., d_p, d_1, ..., d_p].
    """
    Y, _, _ = symorth(X)
    YAY = Phi(Y.T @ dotA(Y))
    D, S = williamsondiag(YAY)
    D = np.hstack([D, D])
    Y = Y @ S
    return Y, D


# ---------------------------------------------------------------------------
# Riemannian gradient method on the symplectic Stiefel manifold
# ---------------------------------------------------------------------------

def spopt(X, fun, opts):
    """
    Riemannian gradient method on Sp(2n, 2k).

    Solves:  min f(X)  s.t.  X^T J_{2n} X = J_{2k}

    Parameters
    ----------
    X : ndarray
        Initial point (2n x 2k) satisfying X^T J X = J_{2k}.
    fun : callable
        fun(X) -> (fval, grad).
    opts : dict
        Options dictionary; missing keys use defaults.

    Returns
    -------
    X : ndarray
        Computed solution.
    itr : int
        Number of iterations.
    (optionally rec, recdn if testrec == 'on')
    """
    if X is None:
        raise ValueError('input X is an empty matrix')

    nn, kk = X.shape
    n = nn // 2
    k = kk // 2

    # Default options
    default_opts = {
        'xtol': 1e-6, 'gtol': 1e-6, 'ftol': 1e-12,
        'mxitr': 50000, 'record': 0,
        'tau': 1e-3, 'maxtau': 1e5, 'mintau': 1e-8,
        'rhols': 1e-4, 'eta': 0.1, 'gamma': 0.85,
        'nt': 5, 'stepsize': 4,
        'retr': 1, 'pg': 1, 'metric': 1,
    }
    for key, value in default_opts.items():
        if key not in opts:
            opts[key] = value
    if 'pm' not in opts:
        opts['pm'] = 0.5 if opts['pg'] == 1 else 1

    # Unpack options
    gtol = opts['gtol']
    ftol = opts['ftol']
    rhols = opts['rhols']
    eta = opts['eta']
    gamma = opts['gamma']
    tau = opts['tau']
    maxtau = opts['maxtau']
    mintau = opts['mintau']
    record = opts['record']
    nt = opts['nt']
    retr = opts['retr']
    pm = opts['pm']
    pg = opts['pg']
    metric = opts['metric']
    stepsize = opts['stepsize']

    # Force quasi-geodesic retraction for Euclidean metric
    if metric != 1:
        retr = 2
        metricname = 'Euclidean'
    else:
        metricname = 'Canonical-like'
    retrname = 'Cayley' if retr == 1 else 'quasi-geodesic'

    # Symplectic structure J_{2k}
    J2k = np.block([
        [np.zeros((k, k)), np.eye(k)],
        [-np.eye(k), np.zeros((k, k))]
    ])

    # Evaluate objective and gradient
    F, G = fun(X)
    out = {'nfe': 1, 'fvals': [], 'kkts': [], 'feaXs': [], 'times': []}

    # Auxiliary matrices
    XJ = np.hstack([-X[:, k:], X[:, :k]])
    JX = np.vstack([X[n:, :], -X[:n, :]])

    # Riemannian gradient (projected gradient PG)
    if metric == 1:
        GX = 0.5 * pm * G.T @ X
        if k < n:
            if pg == 1:
                XX = X.T @ X
                invXXXJG = np.linalg.solve(XX, JX.T @ G)
                PG = G - JX @ invXXXJG + X @ GX.T
            else:
                XJG = XJ.T @ G
                JXXJG = JX @ XJG
                PG = (G - JXXJG - XJ @ (JX.T @ G)
                      + XJ @ (JX.T @ JXXJG) + X @ GX.T)
        else:
            PG = X @ GX.T
    else:
        XX = X.T @ X
        JXG = JX.T @ G
        skewXJG = JXG - JXG.T

    # Prepare retraction operators
    if retr == 1:
        invH = True
        eye2n = np.eye(2 * n)
        if k < n / 2:
            invH = False
            eye2k = np.eye(2 * k)
            eye4k = np.eye(4 * k)

        if invH:
            PGXJ = -PG @ XJ.T
            H = 0.5 * (PGXJ + PGXJ.T)           # symmetric part
            HJ = np.hstack([-H[:, n:], H[:, :n]])
            RJX = H @ JX
        else:
            U = np.hstack([-PG, XJ])
            PGJPG = np.vstack([PG[n:, :], -PG[:n, :]]).T @ PG
            VJU = np.block([[GX.T, J2k.T], [PGJPG, -GX]])
            VJX = np.vstack([eye2k,
                             np.hstack([GX[:, k:], -GX[:, :k]])])
    else:
        eye2k = np.eye(2 * k)
        if metric == 1:
            W = np.hstack([-GX[:, k:], GX[:, :k]])
            W = W + W.T
        else:
            Omega = lyap(XX, skewXJG)
            W = -JXG + XX @ Omega
            W = -0.5 * (W + W.T)

    # Initial error
    XFeasi = np.linalg.norm(X.T @ JX - J2k, 'fro')
    if metric == 1:
        dtX = PG @ (XJ.T @ JX) + XJ @ (PG.T @ JX)
    else:
        dtX = G - JX @ Omega
    nrmG = np.linalg.norm(dtX, 'fro')

    # Record initial state
    out['fvals'].append(F)
    out['kkts'].append(nrmG)
    out['feaXs'].append(XFeasi)
    out['times'].append(0)
    t_start = time.time()

    # Nonmonotone line-search parameters
    Q = 1
    Cval = F

    if record >= 1:
        print('-' * 72)
        print(f'Solver: {metricname} metric, {retrname} retraction')
        print('----- Riemannian Gradient Method with Line Search -----')
        print(f"{'Iter':>4} {'tau':>9} {'F(X)':>10} {'nrmG':>9} "
              f"{'XDiff':>9} {'FDiff':>9} {'XFeasi':>9}")
        print(f"{0:4d}  {'':8} {F:4.3e} {nrmG:3.2e} {'':10} "
              f"{'':6} {XFeasi:3.2e} {'':2}")

    # Convergence history
    rec = []
    recdn = []

    # Main iteration loop
    for itr in range(1, opts['mxitr'] + 1):
        if time.time() - t_start > _TIME_LIMIT:
            out['msg'] = 'exceed time limit'
            _method_state['timeout'] = True
            break
        if testrec == 'on':
            rec.append(compute_subdis(X, S0))
            recdn.append(get_process_cpu_time() - WALLT0 - WALLT1)

        XP = X.copy()
        FP = F
        dtXP = dtX.copy()

        # Nonmonotone line search
        nls = 1
        deriv = rhols * abs(iprod(G, dtXP))

        while True:
            if retr == 1:
                # Cayley retraction
                if invH:
                    X = np.linalg.solve(eye2n - tau * HJ,
                                        XP + tau * RJX)
                else:
                    aa = np.linalg.solve(eye4k + 0.5 * tau * VJU, VJX)
                    X = XP + U @ (tau * aa)
            else:
                # Quasi-geodesic retraction
                U = np.hstack([XP, -tau * dtX])
                JWt = tau * np.vstack([W[k:, :], -W[:k, :]])
                if nls == 1:
                    JZJZ = (np.hstack([-dtX[:, k:], dtX[:, :k]]).T
                            @ np.vstack([dtX[n:, :], -dtX[:n, :]]))
                H = np.block([[-JWt, -(tau ** 2) * JZJZ],
                              [eye2k, -JWt]])
                ExpH = la.expm(H)
                X = U @ (ExpH[:, :2 * k] @ la.expm(JWt))

            F, G = fun(X)
            out['nfe'] += 1

            if F <= Cval - tau * deriv or nls >= nt:
                break
            tau = eta * tau
            nls += 1

        # Recompute auxiliary matrices
        XJ = np.hstack([-X[:, k:], X[:, :k]])
        JX = np.vstack([X[n:, :], -X[:n, :]])

        if metric == 1:
            GX = 0.5 * pm * G.T @ X
            if k < n:
                if pg == 1:
                    XX = X.T @ X
                    invXXXJG = np.linalg.solve(XX, JX.T @ G)
                    PG = G - JX @ invXXXJG + X @ GX.T
                else:
                    XJG = XJ.T @ G
                    JXXJG = JX @ XJG
                    PG = (G - JXXJG - XJ @ (JX.T @ G)
                          + XJ @ (JX.T @ JXXJG) + X @ GX.T)
            else:
                PG = X @ GX.T
        else:
            XX = X.T @ X
            JXG = JX.T @ G
            skewXJG = JXG - JXG.T

        if retr == 1:
            if invH:
                PGXJ = -PG @ XJ.T
                H = 0.5 * (PGXJ + PGXJ.T)
                HJ = np.hstack([-H[:, n:], H[:, :n]])
                RJX = H @ JX
            else:
                U = np.hstack([-PG, XJ])
                PGJPG = np.vstack([PG[n:, :], -PG[:n, :]]).T @ PG
                VJU = np.block([[GX.T, J2k.T], [PGJPG, -GX]])
                VJX = np.vstack([eye2k,
                                 np.hstack([GX[:, k:], -GX[:, :k]])])
        else:
            if metric == 1:
                W = np.hstack([-GX[:, k:], GX[:, :k]])
                W = W + W.T
            else:
                Omega = lyap(XX, skewXJG)
                W = -JXG + XX @ Omega
                W = -0.5 * (W + W.T)

        # Convergence metrics
        S_step = X - XP
        XDiff = np.linalg.norm(S_step, 'fro') / np.sqrt(n)
        tauk = tau
        FDiff = abs(FP - F) / (abs(FP) + 1)
        XFeasi = np.linalg.norm(X.T @ JX - J2k, 'fro')

        if metric == 1:
            dtX = PG @ (XJ.T @ JX) + XJ @ (PG.T @ JX)
        else:
            dtX = G - JX @ Omega
        nrmG = np.linalg.norm(dtX, 'fro')

        out['fvals'].append(F)
        out['kkts'].append(nrmG)
        out['feaXs'].append(XFeasi)
        out['times'].append(time.time() - t_start)

        if record >= 1 and itr % 15 == 0:
            print(f"{itr:4d}  {tauk:3.2e}  {F:4.3e}  {nrmG:3.2e}  "
                  f"{XDiff:3.2e}  {FDiff:3.2e}  {XFeasi:3.2e}  {nls:2d}")

        # BB step size update
        Y_grad = dtX - dtXP
        SY = abs(iprod(S_step, Y_grad))
        if stepsize == 1:      # Alternating BB1 / BB2
            if itr % 2 == 0:
                tau = np.linalg.norm(S_step, 'fro') ** 2 / SY
            else:
                tau = SY / np.linalg.norm(Y_grad, 'fro') ** 2
        elif stepsize == 2:    # BB1
            tau = np.linalg.norm(S_step, 'fro') ** 2 / SY
        elif stepsize == 3:    # BB2
            tau = SY / np.linalg.norm(Y_grad, 'fro') ** 2
        elif stepsize == 4:    # Nocedal & Wright, p.59 (3.60)
            tau = abs(2 * (FP - F) / iprod(G, dtX))

        tau = max(min(tau, maxtau), mintau)

        # Convergence check
        if nrmG < gtol:
            out['msg'] = 'converge'
            break

        if abs(FP - F) < ftol:
            out['msg'] = 'early terminated by function values'
            break

        # Nonmonotone reference value update (Zhang-Hager)
        Qp = Q
        Q = gamma * Qp + 1
        Cval = (gamma * Qp * Cval + F) / Q

    if itr >= opts['mxitr']:
        out['msg'] = 'exceed max iteration'

    if record >= 1:
        print(f"{out['msg']} at...")
        print(f"{itr:4d}  {tauk:3.2e}  {F:4.3e}  {nrmG:3.2e}  "
              f"{XDiff:3.2e}  {FDiff:3.2e}  {XFeasi:3.2e}  {nls:2d}")
        print('-' * 72)

    out['feaX'] = XFeasi
    out['nrmG'] = nrmG
    out['fval'] = F
    out['itr'] = itr

    if testrec == 'on':
        return X, rec, recdn, itr
    else:
        return X, itr


# ---------------------------------------------------------------------------
# Enhanced BB method with adaptive penalty (SympEigPen)
# ---------------------------------------------------------------------------

def eigpen_minimize(x0):
    """
    Minimize the TPM objective via enhanced BB with adaptive penalty.

    Alternates nonmonotone BB gradient steps with penalty updates:
    when the gradient norm drops below a threshold, beta is increased
    and the iterate is reprojected via SRR.

    Parameters
    ----------
    x0 : ndarray
        Initial guess (flattened, length nn * pp).

    Returns
    -------
    x : ndarray
        Optimized iterate (flattened).
    itr : int
        Number of iterations.
    (optionally rec, recdn if testrec == 'on')
    """
    global beta

    x = x0.copy()
    gold = np.zeros(nn * pp)
    flag = 0
    fx, g = obj_fg(x)
    ep = 1e-1 * np.linalg.norm(g)
    fmax = [fx] * 50          # nonmonotone line-search window
    s = np.zeros_like(x)

    rec = []
    recdn = []
    t_start = time.time()

    for it in range(50000):
        if time.time() - t_start > _TIME_LIMIT:
            _method_state['timeout'] = True
            break
        if testrec == 'on':
            X_fin = x.reshape((nn, pp))
            rec.append(compute_subdis(X_fin, S0))
            recdn.append(get_process_cpu_time() - WALLT0 - WALLT1)

        if np.linalg.norm(g) < 1e-7:
            break

        # BB step size
        if flag > 0:
            z = g - gold
            if it % 2 == 1:
                step = np.linalg.norm(s) ** 2 / np.abs(np.sum(s * z))
            else:
                step = np.abs(np.sum(s * z)) / np.linalg.norm(z) ** 2
        else:
            step = 1e-4

        step = (0.99 + 0.01 * np.random.rand()) * max(1e-8, min(1e5, step))
        flag += 1

        # Penalty adaptation: increase beta and reproject
        if np.linalg.norm(g) < ep:
            ep *= 0.1
            X = x.reshape(nn, pp)
            S, D = SRR(X)
            maxD = np.max(D)
            flag = 0
            beta = 1.1 * maxD
            Y = S @ np.diag(np.sqrt(1.0 - D / beta))
            x = Y.flatten()
            fx, g = obj_fg(x)

        # Nonmonotone line search
        if flag > 0:
            step_t = step
            gnorm = np.linalg.norm(g)
            for itsub in range(5):
                xnew = x - step_t * g
                fxnew, gnew = obj_fg(xnew)
                if fxnew < max(fmax) - 0.5 * step_t * gnorm ** 2:
                    break
                step_t *= 0.5

            fmax = fmax[1:] + [fxnew]
            s = xnew - x
            x = xnew.copy()
            gold = g.copy()
            g = gnew.copy()
            fx = fxnew

    if testrec == 'on':
        return x, rec, recdn, it + 1
    else:
        return x, it + 1


# ---------------------------------------------------------------------------
# Callback for scipy.minimize
# ---------------------------------------------------------------------------

def callback(x, *_):
    """Enforce per-method time limit and record convergence history."""
    global EP
    _last_x[0] = x.copy()
    if time.time() - _method_t0 > _TIME_LIMIT:
        _method_state['timeout'] = True
        raise _TimeLimitExceeded()
    if np.linalg.norm(obj_grad(x)) < EP:
        EP *= 0.1
        if testrec == 'on':
            X_fin = x.reshape(nn, pp)
            rec = compute_subdis(X_fin, S0)
            wt = get_process_cpu_time() - WALLT0 - WALLT1
            history.append({'x': x.copy(), 'fun': obj_fun(x),
                            'rec': rec, 'recdn': wt})


# ===========================================================================
# Experiment execution
# ===========================================================================

print(f'\nn = {n}')

# --- Reference: direct eigendecomposition of J @ A ---
eigs_ok = True  # False only when eigs was attempted but failed
if testeigs == 'on':
    t_start = get_process_cpu_time()
    JnA = Jn * A
    if test == 's':
        JnA = JnA.toarray()
    try:
        L, X_eigs = eigs(JnA, k=pp, which='SM', rng=_eigs_rng)

        D = np.real(-1j * L)
        ID = np.argsort(D)
        D = D[ID]
        S0 = X_eigs[:, ID]
        D = D[p:pp].copy()
        S0 = S0[:, p:pp].copy()
        S0 = np.hstack([np.real(S0), np.imag(S0)])

        t_end = get_process_cpu_time() - t_start
        print('### eigs ###')
        print(D)
        print(f'wall clock time: {t_end} second(s)')
        print('Residue-eigs = ',
              np.linalg.norm(JnA @ X_eigs - X_eigs @ np.diag(L), 'fro'))
        print('SubDis-eigs = ', 0.0)
        print('##############')
    except Exception as exc:
        L, X_eigs = np.linalg.eig(JnA)

        D = np.real(-1j * L)
        ID = np.argsort(D)
        D = D[ID]
        S0 = X_eigs[:, ID]
        D = D[n:n + p].copy()
        S0 = S0[:, n:n + p].copy()
        S0 = np.hstack([np.real(S0), np.imag(S0)])

        t_end = get_process_cpu_time() - t_start
        print('### eigs ###')
        print(D)
        print(f'wall clock time: {t_end} second(s)')
        print('Residue-eigs = ',
              np.linalg.norm(JnA @ X_eigs - X_eigs @ np.diag(L), 'fro'))
        print('SubDis-eigs = ', 0.0)
        print('##############')

# --- Riemannian method (spopt) ---
if testrm == 'on':
    _method_state['timeout'] = False
    t_start = get_process_cpu_time()
    if testrec != 'on':
        X_fin, it_rie = spopt(X_ref, obj_fun_grad, {})
    else:
        WALLT0 = get_process_cpu_time()
        WALLT1 = 0.0
        X_fin, rec_rie, recdn_rie, it_rie = spopt(X_ref, obj_fun_grad, {})

    L, S = williamsondiag(Phi(X_fin.T @ A @ X_fin))
    D = np.array([L[i % p] for i in range(pp)])
    Y = X_fin @ S

    t_end = get_process_cpu_time() - t_start
    print(f'\n{D[:p]}')
    print(f'wall-clock time of RM = {t_end} second(s)')
    if _method_state['timeout']:
        print('iteration number of RM = -- (TIMEOUT)')
    else:
        print(f'iteration number of RM = {it_rie}')
    print(f'Residue-RM = {compute_residue(Y, D)}')
    print(f'SubDis-RM = {compute_subdis(X_fin, S0) if eigs_ok else "--"}')

# --- L-BFGS-B ---
beta = beta0
x_init_np = X_ref.flatten()
EP = 0.1 * np.linalg.norm(obj_grad(x_init_np))
_method_t0 = get_process_cpu_time()
t_start = _method_t0
_last_x = [x_init_np.copy()]
_method_state['timeout'] = False
if testrec == 'on':
    history = []
    WALLT0 = get_process_cpu_time()
    WALLT1 = 0.0
try:
    res = minimize(obj_fg, x_init_np, method='L-BFGS-B', jac=True,
                   tol=1e-14, callback=callback)
except _TimeLimitExceeded:
    res = None
t_end = get_process_cpu_time() - t_start

X_fin = (_last_x[0] if res is None else res.x).reshape((nn, pp))
Y, D = SRR(X_fin)
print(f'\n{D[:p]}')
print(f'wall-clock time of LBFGS = {t_end} second(s)')
if res is not None:
    print(f'iteration number of LBFGS = {res.nit}')
else:
    print('iteration number of LBFGS = -- (TIMEOUT)')
print(f'Residue-LBFGS = {compute_residue(Y, D)}')
print(f'SubDis-LBFGS = {compute_subdis(X_fin, S0) if eigs_ok else "--"}')
if testrec == 'on':
    rec_lbfgs = [h['rec'] for h in history]
    recdn_lbfgs = [h['recdn'] for h in history]

# --- TNC ---
beta = beta0
x_init_np = X_ref.flatten()
EP = 0.1 * np.linalg.norm(obj_grad(x_init_np))
_method_t0 = get_process_cpu_time()
t_start = _method_t0
_last_x = [x_init_np.copy()]
_method_state['timeout'] = False
if testrec == 'on':
    history = []
    WALLT0 = get_process_cpu_time()
    WALLT1 = 0.0
try:
    res = minimize(obj_fg, x_init_np, method='TNC', jac=True,
                   tol=1e-14, callback=callback)
except _TimeLimitExceeded:
    res = None
t_end = get_process_cpu_time() - t_start

X_fin = (_last_x[0] if res is None else res.x).reshape((nn, pp))
Y, D = SRR(X_fin)
print(f'\n{D[:p]}')
print(f'wall-clock time of TNC = {t_end} second(s)')
if res is not None:
    print(f'iteration number of TNC = {res.nit}')
else:
    print('iteration number of TNC = -- (TIMEOUT)')
print(f'Residue-TNC = {compute_residue(Y, D)}')
print(f'SubDis-TNC = {compute_subdis(X_fin, S0) if eigs_ok else "--"}')
if testrec == 'on':
    rec_tnc = ([rec_lbfgs[0]] if rec_lbfgs else []) \
        + [h['rec'] for h in history]
    recdn_tnc = ([recdn_lbfgs[0]] if recdn_lbfgs else []) \
        + [h['recdn'] for h in history]

# --- BB (SympEigPen) ---
beta = beta0
x_init_np = X_ref.flatten()
_method_state['timeout'] = False
t_start = get_process_cpu_time()
if testrec != 'on':
    x_final, it_bb = eigpen_minimize(x_init_np)
else:
    WALLT0 = get_process_cpu_time()
    WALLT1 = 0.0
    x_final, rec_bb, recdn_bb, it_bb = eigpen_minimize(x_init_np)
t_end = get_process_cpu_time() - t_start

X_fin = x_final.reshape((nn, pp))
Y, D = SRR(X_fin)
print(f'\n{D[:p]}')
print(f'wall-clock time of BB = {t_end} second(s)')
if _method_state['timeout']:
    print('iteration number of BB = -- (TIMEOUT)')
else:
    print(f'iteration number of BB = {it_bb}')
print(f'Residue-BB = {compute_residue(Y, D)}')
print(f'SubDis-BB = {compute_subdis(X_fin, S0) if eigs_ok else "--"}')

# --- Convergence plot ---
if testrec == 'on':
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'font.size': 20,
        'axes.titlesize': 24,
        'axes.labelsize': 20,
        'xtick.labelsize': 18,
        'ytick.labelsize': 18,
        'figure.figsize': (8, 6),
        'figure.dpi': 400,
        'lines.linewidth': 3,
        'lines.markersize': 3,
    })
    plt.figure()
    plt.xlabel('Wall-clock time (seconds)', fontsize=18)
    plt.ylabel('Golub Werman Subspace Error', fontsize=18)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.semilogy(recdn_rie, rec_rie, ':', label='Riemannian')
    plt.semilogy(recdn_lbfgs, rec_lbfgs, '-.', label='TPM-LBFGS')
    plt.semilogy(recdn_tnc, rec_tnc, '--', label='TPM-TNC')
    plt.semilogy(recdn_bb, rec_bb, '-', label='TPM-SympEigPen')
    plt.legend(loc='upper right', frameon=True, shadow=True, fontsize=18)
    plt.savefig('error-time-' + test + '-' + str(n) + '-' + str(p) + '.png',
                dpi=400, bbox_inches='tight', facecolor='white')

