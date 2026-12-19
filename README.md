# Numerical Topological Invariants of Momentum-Space Crystallographic Groups

A numerical implementation of algebraic topological invariants for momentum-space crystallographic groups (MCGs), using **SVD alignment** and **continuous phase lifting**. The calculations are validated against known Chern numbers and independent Berry-curvature and Berry-phase formulas.

The main example is a **three-dimensional four-band didicosm model** with momentum-space group $P2_12_12_1$ and invariants valued in $\mathbb Z_4\oplus\mathbb Z_4$. It realizes order-four topological classes at one and three occupied bands.

## Overview

The procedure constructs a smooth basis of occupied bands on an open, contractible region of momentum space. Periodicity is not imposed on this basis; symmetry sewing retains the boundary-identification information.

1. Diagonalize the Bloch Hamiltonian on an enlarged rectangular momentum grid.
2. Align neighboring occupied bases using singular value decomposition.
3. Construct the sewing matrices and lift their determinant phases to real-valued phase functions.
4. Check consistency on every interior grid edge, including transverse edges outside the alignment and lifting trees.
5. Evaluate the algebraic invariants and compare them with independent Berry calculations under the stated coordinate conventions.

The method requires a spectrally isolated occupied subspace. Crossings within the occupied bands are allowed.

## Getting started

Install the notebook dependencies in your Python environment:

```bash
python -m pip install numpy matplotlib pandas jupyterlab
```

Launch JupyterLab from the folder containing the notebook:

```bash
jupyter lab
```

Open **`Summary_refined.ipynb`** and run all cells from a fresh kernel. The notebook is self-contained and includes its Hamiltonians, symmetry representations, numerical helpers, benchmark calculations, and plotting code.

The notebook is organized into four sections:

| Section | Contents |
|---|---|
| Setting up | Diagonalization, gap diagnostics, SVD alignment, symmetry sewing, phase lifting, and Berry links |
| QWZ and Haldane | Chern-number benchmarks and an algebraically computed Haldane phase diagram |
| Brillouin Klein bottle | Comparison of algebraic and Berry invariants, with gapless cases explicitly flagged |
| Four-band didicosm | Symmetry checks, gap bound, invariant comparison, and continuity diagnostics |

## Numerical method

### SVD alignment

Let $\Psi_{i+1}$ contain the raw occupied eigenvectors at the next momentum point, and let $\Phi_i$ be the already aligned basis. Compute

$$
\Phi_i^\dagger\Psi_{i+1}=L\Sigma R^\dagger,
\qquad
\Phi_{i+1}=\Psi_{i+1}RL^\dagger.
$$

This unitary rotation minimizes the Frobenius distance between neighboring bases while preserving the occupied projector. For multiple occupied bands, the aligned columns need not remain individual energy eigenstates.

In three dimensions, coordinate paths fill a line, then a plane, then a box. The diagnostics measure neighboring basis differences in **all three directions**, not only along the chosen paths. Overlap singular values are gauge invariant and are not increased by alignment.

### Continuous phase lifting

For a symmetry $\gamma$, the sewing convention is

$$
\mathcal U_\gamma(\mathbf k)
=\Phi(\mathbf k)^\dagger U_\gamma(\gamma^{-1}\mathbf k)
\Phi(\gamma^{-1}\mathbf k),
\qquad
\det\mathcal U_\gamma(\mathbf k)=e^{2\pi i\phi_\gamma(\mathbf k)}.
$$

The code fixes one root branch, propagates principal phase increments along a spanning tree, and checks every neighboring edge for consistency. The phase functions are expressed in **cycles** and need not lie within a single principal interval.

Checks include sewing unitarity, phase-lift residuals, re-exponentiation errors, and the maximum absolute difference of the lifted phase across all grid edges. Refinement is essential: a coarse grid can miss whole phase turns even when its discrete consistency checks pass.

## Benchmarks

With the notebook's Berry convention $A=i\operatorname{Tr}(\Phi^\dagger d\Phi)$:

| Model | Parameters | Expected Chern number |
|---|---|---:|
| Qi–Wu–Zhang | $m=1.5$ | $-1$ |
| Honeycomb Haldane | $M=0$, $t_1=1$, $t_2=0.15$, $\phi=\pi/2$ | $+1$ |
| Honeycomb Haldane | $M=1.2$, otherwise as above | $0$ |

The Haldane phase diagram is calculated using `chern_algebra`, with analytic boundaries overlaid:

$$
\frac{M}{t_2}=\pm3\sqrt3\sin\phi.
$$

The default diagram uses `n=24`. The coarser choice `n=16` misclassified eight points near the phase boundary on the supplied parameter grid, illustrating why integer-valued output alone does not establish convergence.

For the Klein-bottle model, the notebook retains the supplied parameter set and separately tests a gapped reference set. The supplied set has sampled gap closings at one and three occupied bands; those cases are recorded as unresolved rather than assigned a gapped invariant.

## Four-band didicosm model

The symmetry actions are

$$
\gamma_y(k_x,k_y,k_z)=(\pi-k_x,k_y+\pi,-k_z),
\qquad
\gamma_z(k_x,k_y,k_z)=(-k_x,\pi-k_y,k_z+\pi),
$$

with representations

$$
U_y=-\sigma_y\otimes\sigma_z,
\qquad
U_z=-\sigma_x\otimes\sigma_y.
$$

The four internal states are coupled by onsite transitions and nearest-neighbor hopping. The notebook defines the Hamiltonian explicitly, using

```python
# t, v, J, w, lambda_c, lambda_s, eta, m_x, m_y, m_z
DIDICOSM_PARAMS = (1., .95, 2., 1.90, .18, .12, .06, .04, .07, .05)
```

For these parameters, comparison with a flat-band reference Hamiltonian gives a **global lower bound of 0.90 on all three direct and indirect gaps**. This bound is independent of momentum-grid sampling.

### Reproduced invariants

| Occupied bands | Algebraic coordinates | Original Berry coordinates | Berry results in algebraic coordinates |
|---:|:---:|:---:|:---:|
| 1 | $(0,3)$ | $(0,1)$ | $(0,3)$ |
| 2 | $(2,0)$ | $(2,0)$ | $(2,0)$ |
| 3 | $(0,3)$ | $(0,1)$ | $(0,3)$ |

The comparison uses the fixed coordinate map

$$
(\nu_1^{B},\nu_2^{B})\longmapsto
(\nu_1^{B},-\nu_2^{B})\pmod4.
$$

Thus the two methods agree under the stated convention. The one- and three-band occupied subspaces realize an order-four class; the two-band occupied subspace realizes a nontrivial order-two class.

The comparison table uses `n=16` for the algebraic calculation and `N=192` for each Berry surface direction, with `4*N=768` path segments. The largest deviation of the finest Berry results from their nearest integers is below $3.2\times10^{-6}$.

### Continuity figure

The notebook generates `didicosm_four_panel.png` and a PDF version:

| Panel | Quantity |
|---|---|
| (a) | Maximum neighboring basis differences $d_x,d_y,d_z$ versus grid resolution |
| (b) | Lifted phase function $\phi_{\gamma_y}(k_x,k_y,0)$ |
| (c) | Lifted phase function $\phi_{\gamma_z}(k_x,k_y,0)$ |
| (d) | Maximum neighboring lifted-phase increments for both symmetries versus grid resolution |

Panels (a) and (d) maximize over **all interior edges of the respective three-dimensional grids**. Panels (b) and (c) show the $k_z=0$ slices at `n=24`. The refinement sequence is `n = 4, 8, 12, 16, 24` for one occupied band.

## Changing parameters and resolutions

Edit the configuration cell in the didicosm section:

```python
N_OCC = (1, 2, 3)
N_PAPER = 16
N_VALUES = (4, 8, 12, 16, 24)
BERRY_N = (24, 48, 96, 192)
```

- `n` is the number of intervals per $\pi$. The basis grid covers $[-2\pi,2\pi]^3$, and the phase grid covers $[-\pi,2\pi]^3$.
- Use even `n` to include the additional $\pi/2$ base point.
- `N` controls subdivisions along each Berry surface parameter; the corresponding paths use `4*N` segments.
- The four-panel visualization uses `r=1`, so retain that occupied rank when running the plotting cells.
- Hamiltonians accept momentum arrays with coordinates on the last axis: `k.shape = (..., dim)`.

At fixed band count, the three-dimensional grid calculation has approximately cubic time and memory scaling in `n`. Changing physical parameters requires checking the gaps and convergence again. The notebook stops if its analytic gap certificate becomes inconclusive; this does not by itself prove a gap closing.

## Generated output

Running the notebook creates a `didicosm_results/` directory containing:

| File | Contents |
|---|---|
| `comparison.csv` | Algebraic–Berry invariant comparison and sampled gaps |
| `berry_convergence.csv` | Surface fluxes, path phases, raw invariants, and integer residuals |
| `continuity_convergence.csv` | Basis and lifted-phase increments, overlap and consistency diagnostics |
| `lifted_phases.npz` | Full phase grids, momentum axes, parameters, and resolution |
| `didicosm_four_panel.png` | Four-panel figure |
| `didicosm_four_panel.pdf` | PDF figure for inclusion in a manuscript |

Algebraic phase fields use cycles; Berry fluxes and path phases use radians. Failed didicosm evaluations are retained in `didicosm_failures` for inspection.

## Interpretation and limitations

A smooth Hamiltonian alone does not guarantee a smooth occupied projector: the selected bands must remain separated from the remaining bands. A positive sampled direct gap is not proof of a global gap, and an indirect band overlap does not necessarily imply a same-momentum band touching.

The diagnostics test discrete consistency and convergence. They do not prove continuum smoothness from a single finite grid. Physical endpoint sewing is required for the Berry paths, and integer rounding is accepted only with the reported residual and refinement checks.

## References

- T. R. Liu, Z. Zhang, and Y. X. Zhao, *A Cohomological Framework for Topological Phases from Momentum-Space Crystallographic Groups*. [arXiv:2512.21844](https://arxiv.org/abs/2512.21844).
- A. A. Soluyanov and D. Vanderbilt, *Smooth gauge for topological insulators*, Physical Review B **85**, 115415 (2012). [DOI:10.1103/PhysRevB.85.115415](https://doi.org/10.1103/PhysRevB.85.115415).
- T. Fukui, Y. Hatsugai, and H. Suzuki, *Chern Numbers in Discretized Brillouin Zone: Efficient Method of Computing (Spin) Hall Conductances*, Journal of the Physical Society of Japan **74**, 1674–1677 (2005). [DOI:10.1143/JPSJ.74.1674](https://doi.org/10.1143/JPSJ.74.1674).

The didicosm Berry implementation retains the oriented surfaces and screw closures documented in the notebook and the accompanying manuscript. Consult those definitions when comparing invariant conventions.
