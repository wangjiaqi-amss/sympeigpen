================================================================================
SympEigPen: Symplectic Eigenvalue Problem — Numerical Experiments
================================================================================

Numerical experiments for the symplectic eigenvalue problem of symmetric
positive definite (SPD) matrices.

Given an SPD matrix A in R^{2n x 2n}, the symplectic eigenvalue problem
seeks a symplectic matrix S and positive diagonal D such that

    S^T A S = diag(D, D),    S^T J_n S = J_p,

where J_n = [0, I_n; -I_n, 0].

The code solves this problem via the Trace-Penalty Model (TPM) with an
enhanced BB method (SympEigPen), and compares against Riemannian
optimization, L-BFGS, and TNC.

Author: Jiaqi Wang (LSEC, AMSS), Nachuan Xiao (SDS, CUHK-SZ), Xin Liu (LSEC, AMSS)


================================================================================
Requirements
================================================================================

  Package     Version (tested)
  ---------   ----------------
  Python      3.13+
  NumPy       2.x
  SciPy       1.17+
  Matplotlib  (only for convergence plots)

BLAS backend: OpenBLAS (single-threaded; enforced at import time).


================================================================================
Quick Start
================================================================================

Run a single experiment (dense, n=200, p=10, auto beta, all methods):

    python sympeigpen.py 200 10 -1 d on on off

Run the full batch and generate a LaTeX table:

    python sympeigpen.py batch


================================================================================
Command-Line Interface
================================================================================

Single run
----------

    python sympeigpen_fixed_latest.py <n> <p> <beta> <test> <testeigs> <testrm> <testrec>

  Argument    Type    Description
  ---------   ----    -----------
  n           int     Half-dimension of A; matrix is 2n x 2n
  p           int     Number of symplectic eigenpairs to compute
  beta        float   Penalty parameter; use -1 for auto
                      (beta = tr(A) / (n - p + 1))
  test        str     Matrix type: d (dense), s (sparse), slr (sparse+low-rank)
  testeigs    str     on/off: compute reference solution via eigs
  testrm      str     on/off: run Riemannian method
  testrec     str     on/off: record convergence history and generate plot

Batch run
---------

    python sympeigpen.py batch [d|s|slr]

See "Batch Mode" section below for details.


================================================================================
Matrix Types
================================================================================

All matrices are SPD with eigenvalues scaled to [1, n].

  Code  Type                Construction
  ----  ------------------  ----------------------------------------------
  d     Dense               A = Phi(G), random Gaussian, shifted & scaled
  s     Sparse              A = Phi(S), scipy.sparse.random with density 10/n
  slr   Sparse + low-rank   A = B + C C^T, sparse B plus rank-10 correction C

Eigenvalue range is enforced via eigs (ARPACK) to find lambda_min
(which='SR') and lambda_max (which='LR'), then affine-transform.


================================================================================
Methods
================================================================================

Four optimization methods are compared on the same problem instance.

1. Reference — eigs (ARPACK)
----------------------------

Direct eigendecomposition of J_n A via scipy.sparse.linalg.eigs with
which='SM' (smallest magnitude). Symplectic eigenvalues are the imaginary
parts of the eigenvalues; the reference subspace S_0 is constructed from
the corresponding eigenvectors.

For very large dimensions (e.g., n = 51200 for sparse types), eigs may
fail to converge. In that case, eigs_ok is set to False, the time is
reported as "--", and subspace distance (SubDis) columns show "--" for all
methods (the reference subspace is unavailable). Residues and wall-clock
times are still reported.

2. RM — Riemannian Gradient Method (spopt)
------------------------------------------

Riemannian gradient descent on the symplectic Stiefel manifold
Sp(2p, 2n), solving

    min_X  (1/2) <X, AX>   s.t.  X^T J_n X = J_p

Features:
  - Canonical-like metric with projected gradient
  - Cayley retraction (or quasi-geodesic for Euclidean metric)
  - Nonmonotone (Zhang-Hager) line search with BB step sizes
  - Analytic Riemannian gradient (no numerical differentiation)

3. LBFGS — L-BFGS-B via scipy.optimize.minimize
-----------------------------------------------

Minimizes the TPM penalty objective

    f(X) = (1/2) <X, AX> + (beta/4) ||X^T J_n X - J_p||_F^2

over the unconstrained Euclidean space, with analytic gradient supplied
(jac=True). After convergence, the iterate is projected onto the
symplectic Stiefel manifold via Symplectic Rank Reduction (SRR).

4. TNC — Truncated Newton via scipy.optimize.minimize
-----------------------------------------------------

Same TPM objective and gradient as LBFGS, using the TNC solver. SRR
projection is applied post-optimization.

5. BB — Enhanced BB with Adaptive Penalty (SympEigPen)
------------------------------------------------------

The main proposed method. Alternates nonmonotone BB gradient steps with
adaptive penalty updates: when the gradient norm drops below a threshold
epsilon, the penalty beta is increased and the iterate is reprojected via
SRR. This drives the iterates toward feasibility without expensive
second-order information.


================================================================================
Batch Mode
================================================================================

Batch mode automates running all dimension configurations and generates a
LaTeX table matching the paper format.

    python sympeigpen.py batch        # all three types
    python sympeigpen.py batch d       # dense only
    python sympeigpen.py batch s       # sparse only
    python sympeigpen.py batch slr     # sparse+low-rank only

Configuration
-------------

  Parameter    Value
  ----------   ------------------------------------------------------
  p            10
  beta         auto (-1)
  Dimensions   d: 200-12800; s/slr: 200-51200

Edit the _BATCH, _P, and _BETA variables near the top of the batch block
to customize.

Features
--------

  - Subprocess isolation: each dimension runs in a separate subprocess,
    preventing memory leaks across runs.
  - JSON caching (batch_results.json): results are saved after each run;
    re-running skips completed entries (resumable).
  - LaTeX output (table_time_err_res.tex): generates the final table with
    three sections (Dense / Sparse / Sparse+low-rank), columns for
    t_eigs and (t, E, R) per method.
  - Per-subprocess timeout: 5 hours (18000 s), accommodating up to
    4 methods x 1 h + eigs + overhead.


================================================================================
Output Format
================================================================================

Single run (stdout)
-------------------

Each method prints:

    [d_1 d_2 ... d_p]
    wall-clock time of <METHOD> = <seconds> second(s)
    iteration number of <METHOD> = <iter>          # or "-- (TIMEOUT)"
    Residue-<METHOD> = <value>
    SubDis-<METHOD> = <value>                      # or "--" if eigs failed

Metrics:
  Time      t     Wall-clock time in seconds
  Residue   R     Relative residual ||AX + J_n X J_n diag(D, D)||_F / ||AX||_F
  SubDis    E     Golub-Werman subspace distance ||P1 - P2||_F to reference

Convergence plot
----------------

When testrec=on, a plot error-time-<test>-<n>-<p>.png is generated showing
SubDis vs. wall-clock time for all four methods.


================================================================================
Key Design Decisions
================================================================================

Deterministic RNG
-----------------

np.random.seed(42) controls matrix generation. Additionally,
_eigs_rng = np.random.default_rng(42) is passed to every eigs call via
the rng= parameter.

  Why: In SciPy >= 1.17, eigs (ARPACK) defaults to rng=None, which calls
  np.random.default_rng(None) — drawing a seed from OS entropy. This is
  independent of np.random.seed and causes run-to-run variation in
  eigenvectors (eigenvalues agree to machine precision, but the optimizer
  amplifies the difference). Passing a seeded Generator ensures full
  reproducibility.

Per-method time limit
---------------------

Each optimization method has a 1-hour (3600 s) wall-clock limit
(_TIME_LIMIT).

  Method     Mechanism
  --------   --------------------------------------------------------------
  RM         Time check at the top of each iteration loop; breaks on exceed
  LBFGS/TNC  Callback checks time; raises _TimeLimitExceeded, caught by
             try/except; last iterate is preserved
  BB         Time check at the top of each iteration loop; breaks on exceed

On timeout, the iteration count prints "-- (TIMEOUT)", but wall-clock
time, Residue, and SubDis are still reported from the last iterate.

Single-threaded BLAS
--------------------

MKL_NUM_THREADS=1 and OMP_NUM_THREADS=1 are set before NumPy import,
ensuring deterministic single-threaded execution (OpenBLAS).

Analytic gradients
------------------

All methods use analytic gradients — no finite-difference approximation
anywhere. The TPM gradient is

    grad f = AX - beta * J_n X (X^T J_n X - J_p)


================================================================================
Code Structure
================================================================================

sympeigpen_fixed_latest.py
|
|-- Global configuration          # RNG seeds, time limit, state variables
|-- Utility functions             # Phi, Psi, JnX, sparse_Jn, iprod
|-- Batch mode (if argv[1]=='batch')
|   |-- _BATCH config             # Dimension lists per type
|   |-- _parse()                  # Regex parser for single-run stdout
|   |-- _run()                    # Subprocess launcher
|   `-- LaTeX table generation    # table_time_err_res.tex
|
|-- Problem setup                 # Matrix construction (d/s/slr), beta, X_ref
|-- Objective & gradient          # obj_fg, obj_fun, obj_grad, obj_fun_grad
|-- Metrics                       # compute_residue, compute_subdis
|-- Williamson diagonalization    # williamsondiag()
|-- Symplectic orthogonalization  # symorth()
|-- Symplectic rank reduction     # SRR()
|-- Riemannian method             # spopt()
|-- Enhanced BB (SympEigPen)      # eigpen_minimize()
|-- scipy.minimize callback       # callback() with time-limit enforcement
|
`-- Experiment execution
    |-- eigs reference
    |-- RM (spopt)
    |-- LBFGS (scipy L-BFGS-B)
    |-- TNC (scipy TNC)
    |-- BB (eigpen_minimize)
    `-- Convergence plot (if testrec=on)

Key functions
-------------

  Function           Description
  ----------------   -------------------------------------------------------
  williamsondiag     Williamson diagonalization via Schur decomposition of
                     sqrt(A)^T J sqrt(A)
  symorth            Symplectic orthogonalization: S^T J S = J_{2k}
  SRR                Symplectic rank reduction: symorth + Williamson ->
                     manifold projection
  spopt              Riemannian gradient method with Cayley retraction &
                     nonmonotone line search
  eigpen_minimize    Enhanced BB with adaptive penalty beta and SRR
                     reprojection
  compute_subdis     Golub-Werman subspace distance ||P1 - P2||_F
  compute_residue    Relative residual of the symplectic eigenvalue equation
