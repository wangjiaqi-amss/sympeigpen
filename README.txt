# SympEigPen

Code for **“Exact Quadratic Penalty Function for Symplectic Eigenvalue Problem”**
Author: Jiaqi Wang (LSEC, AMSS), Nachuan Xiao (SDS, CUHK-SZ), Xin Liu (LSEC, AMSS)
(Jiaqi Wang, Nachuan Xiao, Xin Liu; COAP-D-26-00763)

Given a symmetric positive definite (SPD) matrix `A ∈ R^{2n×2n}`, the code computes
its `p` smallest symplectic eigenvalues and the associated symplectic eigenspace by
minimizing the **trace-penalty model (TPM)**

```
min_X  f_β(X) = 1/2 <X, A X> + β/4 ||Xᵀ J_n X − J_p||_F²,     J_k = [0  I_k; −I_k  0]
```

with the Barzilai–Borwein method `SympEigPen-B` (Algorithm 1) and its restarted
variant `SympEigPen` (Algorithm 2). It also ships every baseline used in the paper:
a Riemannian gradient method on the symplectic Stiefel manifold, `L-BFGS-B`, `TNC`,
plain gradient descent and `scipy.eigs`.

Everything needed to reproduce Tables 3–9 and Figures 1–3 is included in the single
file `sympeigpen.py`.

---

## Requirements

| Package | Version |
| --- | --- |
| Python | ≥ 3.10 |
| NumPy | 2.x |
| SciPy | 1.16+ |
| Matplotlib | (only for Figures 1–3) |

No package installation is needed: run the file directly.
For timing experiments use a single-threaded BLAS:

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
```

---

## Quick start

```bash
# solve one small problem with all seven methods and print a summary table
python3 sympeigpen.py demo --family sparse --n 100 --p 5

# tiny smoke test of every experiment (a few minutes)
python3 sympeigpen.py all --quick

# individual experiments
python3 sympeigpen.py beta-scan        # Tables 3–5   (~2 min)
python3 sympeigpen.py ablation         # Tables 7–8   (~4 min)
python3 sympeigpen.py application      # Table 9      (~1 min)
python3 sympeigpen.py convergence      # Figures 1–3  (~25 min)
python3 sympeigpen.py scaling          # Table 6      (hours for the full sizes)
```

Common options:

| option | meaning |
| --- | --- |
| `--out DIR` | output directory (default `results/`) |
| `--seed N` | random seed (default `42`) |
| `--time-limit S` | per-solve wall-clock budget in seconds (default `3600`) |
| `--quick` | tiny problem sizes for a smoke test |
| `--laptop` | (`scaling` only) sizes that fit in 16 GB |
| `--reference {eigs,direct,validated}` | (`scaling` only) reference basis for `E` (default `eigs`) |

---

## Matrix families

The dense and sparse families are affinely rescaled so that
`σ_min(A) = 1` and `σ_max(A) = n`.  The sparse-plus-low-rank family is
`A = B + C Cᵀ`, where `B` is the rescaled sparse matrix and `C Cᵀ` is scaled to
`σ_max(C Cᵀ) = n`; consequently `σ_max(A)` can be as large as `2n`.

| family | construction |
| --- | --- |
| `dense` | `A = (G + Gᵀ)/2`, `G` standard normal, rescaled to `[1, n]` |
| `sparse` | `scipy.sparse.random` with uniform `[0,1]` entries and density **`100/n`** before symmetrization, rescaled to `[1, n]` |
| `lowrank` | `A = B + C Cᵀ`, where `B` is generated as in the sparse case, `C ∈ R^{2n×10}` has uniform `[-1,1]` entries, and `C` is scaled so that `σ_max(CCᵀ) = n` |
| `lattice` | 2D disordered spring–mass lattice (Section 4.4) |

---

## Methods

The code compares the following methods on the same problem instance.

1. **eigs** — ARPACK on `J_n A` (`which="SM"`, tolerance `1e-10`, standard-normal
   starting vector seeded with 42, ARPACK iteration limit 5000); timed
   independently from the reference computation.
2. **RM** — Riemannian gradient method on the symplectic Stiefel manifold with the
   canonical-like metric (`ρ = 1/2`) and the reduced Cayley retraction. Trial step
   `γ = 2|f_k − f_{k−1}| / |Df[Z]|` (as in Manopt) with the Zhang–Hager
   nonmonotone line search (`β = 1e-4`, `δ = 0.1`, `α = 0.85`), `γ ∈ [1e-8, 1e5]`.
3. **TPM–L-BFGS** — `scipy.optimize.minimize` (L-BFGS-B) on the TPM objective with
   the exact gradient.
4. **TPM–TNC** — truncated Newton (`TNC`) on the same objective.
5. **SympEigPen-B** (Algorithm 1) — alternating Barzilai–Borwein steps with a
   nonmonotone (GLL) line search at `β = β_sug`.
6. **SympEigPen** (Algorithm 2) — penalty continuation with the SRR-adaptive update
   `β ← 1.1 · max_j(D_fin)_{jj}`, symplectic Rayleigh–Ritz restarts, and stage
   tolerances `ε⁽⁰⁾ = 0.1`, decay `0.1`.

All methods use the same initial iterate
`X₀ = I[:, [1…p, n+1…n+p]]` and penalty `β_sug = tr(A)/(n − p + 1)`.

The numerical line-search limit is 100 for SympEigPen-B, GD, RM, and
L-BFGS-B.

Utilities implemented in the file: symplectic SVD via the real Schur form of
`Xᵀ J_n X`, Williamson decomposition of `20×20` blocks, SRR recovery,
Golub–Werman subspace error `E`, relative residue `R`, and relative eigenvalue
error `Δ`.

---

## Reproducing the paper

| paper | experiment | command |
| --- | --- | --- |
| Tables 3–5 | penalty-parameter scan | `python3 sympeigpen.py beta-scan` |
| Table 6 | scaling study, `p = 10` | `python3 sympeigpen.py scaling` |
| Tables 7–8 | penalty-update ablation; GD vs SympEigPen-B | `python3 sympeigpen.py ablation` |
| Table 9 | disordered spring–mass lattice | `python3 sympeigpen.py application` |
| Figures 1–3 | subspace error vs elapsed time | `python3 sympeigpen.py convergence` |

The full set takes from minutes (Tables 3–5, 7–9) to hours (Table 6 at the largest
sizes). Run everything with

```bash
python3 sympeigpen.py all
```

or with tiny sizes via `--quick`.

---

## Outputs

Every experiment writes to the output directory (`results/` by default):

* `table_*.tex` — LaTeX tables matching the paper;
* `convergence_*.png` — Figures 1–3;
* `*.csv` / `*.json` — one row per run (wall-clock time, iteration counts,
  subspace error `E`, relative residue `R`, relative eigenvalue error `Δ`,
  termination status).