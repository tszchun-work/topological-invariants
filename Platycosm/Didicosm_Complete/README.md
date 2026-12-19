# Didicosm: from lattice Hamiltonian to continuous symmetry phases

This runnable example uses the eight-orbital hopping Hamiltonian in your
`CZ_didicosm.py` and the alternative didicosm convention in T. R. Liu,
*Cohomological invariants for 3D platycosmos*, supplied file
`Algebraic topological invariants for 3D Platycosmos_2.6.pdf`, Eqs. (36), (39).
It does not replace the lattice Hamiltonian with the illustrative Dirac model.

## Run

```
python -m pip install numpy scipy matplotlib
python didicosm.py
```

Or open `Didicosm_Complete.ipynb`. Default results are already included.
The notebook contains the implementation and can run independently of the .py file.

```
python didicosm.py --meshes 4 8 16 24 --nocc 4
python didicosm.py --meshes 8 16 32 --output finer_results
python didicosm.py --nocc 2 --output rank2_check
```

The last command deliberately stops when it finds the reference rank-two gap
closing. Do not disable this guard just to obtain an integer.
`--params` accepts tx Tx ty Ty tz Tz txy M, in that order.
For the active parameter values in CZ_didicosm.py, use
`--params 1 1 1 1 1 1 1 1`. The bundled results instead use its commented
reference tuple `(1,1,1,1,1,1,0.5,1)`, also used by the reviewed notebook.
The two parameter sets are not silently equated.

Default filling is FOUR occupied bands, explicitly chosen for a gapped complete
example. At this filling the calculated class is (0,0), not a nontrivial phase.
Internal occupied-band degeneracies are allowed. A gap between bands r and r+1
is required. Changing r changes the physical occupied bundle.

The demonstrated run took approximately 40 seconds of mesh computation on the
execution machine, plus gap searches. Runtime depends on your machine. The
97^3 grid can require several GB of peak RAM because multiple frames and
intermediate arrays coexist. Begin with `--meshes 4 8 16` on a smaller machine.
The program diagonalizes in slices and saves phases/cuts rather than full frames.

## 1. Symmetry convention and the correction

All k coordinates are radians. Eq. (36) is converted from fractional coordinates:

- sy(k) = (-kx+pi, ky+pi, -kz)
- sz(k) = (-kx, -ky+pi, kz+pi)
- sy_inverse(k) = (-kx+pi, ky-pi, -kz)
- sz_inverse(k) = (-kx, -ky+pi, kz-pi)

The orbital matrices are explicit permutations (zero-based row indices):

```
Uy = identity(8)[[5,4,7,6,1,0,3,2]]
Uz = identity(8)[[2,3,0,1,6,7,4,5]]
```

The convention is H(gk) = Ug H(k) Ug^dagger. Each matrix is real, unitary,
self-inverse, and they commute. Ordinary 2pi translations have orbital matrix I.
Their fixed signs are part of the specified symmetry representation; covariance
alone cannot fix arbitrary phases multiplying Ug. The program does not fit or
randomly canonicalize them.

The program checks covariance at 101 independent random momenta, Hermiticity,
orbital unitarity, reciprocal translations, squares, and the relators used in
Eq. (39). All correct-convention residuals are below 4e-15 in the bundled run.
For comparison, using fractional half-shifts as radians gives a covariance
residual about 7.75 and is rejected as a convention.

**Typo in the supplied note:** directly composing Eq. (36) gives
(sy sz)^2(k) = k + (2pi,0,0), so geometrically (sy sz)^2 = lx.
Eq. (37k) prints lx ly^2, inconsistent with those affine matrices. We use the
explicit Eq. (36) actions and independently check
sy sz^2 sy^-1 sz^2 = identity and sz sy^2 sz^-1 sy^2 = identity,
which underlie Eq. (39). We retain Eq. (39) as printed: the last arguments
are sz k and sy k, respectively, not another squared action.

Because H is periodic, covariance may hold for g and for g^-1 when they differ
by a reciprocal translation. Covariance alone cannot distinguish them. The
inverse arguments in the sewing formula below must therefore be kept exactly;
never wrap those arguments in the nonperiodic frame.

If a user modification fails covariance, first check momentum units, orbital
ordering, hopping conjugations, affine inverse, and representation convention.
Do not average away a failed symmetry or normalize a nonunitary sewing matrix
and then report an invariant. This program stops on such failures.

## 2. Diagonalization and SVD transport

Frame box: [-2pi,2pi]^3. With n intervals per pi, each axis has 4n+1 points.
For n=4,8,16,24 the grids are 17^3,33^3,65^3,97^3. Endpoint frames are distinct.
The code keeps the lowest r eigenvectors as columns of an 8-by-r frame.

Transport order: x baseline at y=z=-2pi; y lines filling z=-2pi; then z lines
from that plane. Given previous A and raw new B, decompose

```
A^dagger B = L Sigma R^dagger
B_fixed = B R L^dagger
```

The alignment preserves the occupied projector. It never smooths each band
independently across internal degeneracies. Tests include every interior edge
in x,y,z, not just transport edges. The outputs report the maximum Frobenius
frame difference and minimum overlap singular value for each direction.
Orthonormality and projector checks are maximum absolute matrix-entry errors.
A random U(r) input-gauge check verifies the fixed output changes only by the
single starting-frame unitary.

Bundled all-edge maximum differences:

| n | x transverse | y transverse | z transport |
|---|---:|---:|---:|
|4|0.960266|0.577575|0.402925|
|8|0.517865|0.305216|0.208357|
|16|0.262773|0.155434|0.105262|
|24|0.175912|0.103940|0.070282|

These are consistent with O(h) convergence. Finite data cannot itself prove
an asymptotic limit. This is why all three directions and the gap are checked.

Two off-grid searches for rank four find positive minima, the smaller about
1.783615. These searches are numerical evidence, not rigorous global bounds.
For rank two in the reference tuple, a touching was resolved near
(1.2193220482, 0.3629388127, 2.4153680827), with splitting at machine precision.
This invalidates a global gapped rank-two interpretation at that tuple.

## 3. Sewing, continuous lifting, and Eq. (39)

Phase box: [-pi,2pi]^3, with 3n+1 points per axis. Both it and its inverse
symmetry images fit inside the frame box. The program uses exact grid lookup;
it rejects off-grid or out-of-box points instead of rounding/clamping them.

```
Bg(k) = V(k)^dagger Ug V(g^-1 k)
bg(k) = det Bg(k)
bg(k) = exp(i phi_g(k))
```

The program checks sewing unitarity BEFORE extracting its phase. Phases are in
RADIANS throughout; the supplied note uses CYCLES, phi/(2pi).
It unwraps the entire connected phase box with one base branch per generator.
Then, for every neighboring edge p->q, it checks the UNREDUCED residual

```
phi(q) - phi(p) - Arg(bg(q) conjugate(bg(p)))
```

It also compares opposite axis orders for unwrapping. A 2pi discrepancy is an
error, not something to remove modulo 2pi. Failed lifts do not produce classes.
The maximum principal increment is reported for judging mesh resolution.
Even passing these tests cannot exclude an unsampled full turn, so refinement
and the exact smooth-gauge stress test below are included.

Let a=sy and b=sz. Define the radian sum

```
S1(k) = phi_y(k) + phi_z(a^-1 k) + phi_z(b^-1 a^-1 k)
        - phi_y(b^2 k) + phi_z(b^2 k) + phi_z(b k).
```

S2 exchanges y and z everywhere. The results are nu1=S1/(2pi) mod 4 and
nu2=S2/(2pi) mod 4. The program checks integer residuals BEFORE reduction.
A global lift change phi_z -> phi_z+2pi*m changes nu1 by 4m, so its class
is unchanged. Independent per-point branch changes are not allowed.

The tested base points are (0,0,0), (pi/2,0,0), (pi,0,0). Every term's actual
momentum, phase in radians and cycles, sign, and symmetry name is exported to
phase_terms_n*.csv. For k0=0 these include (0,0,2pi), (0,2pi,0), and inverse-image
points such as (-pi,2pi,-pi). Additional arbitrary base points can require
larger phase/frame boxes; the exact-index guard will catch this.

The invariant is (0,0) on every mesh and at all three base points. At the finest
mesh, sewing unitarity error is about 1.02e-14, phase edge residuals below 2e-16
radians, and maximum principal increment about 0.0692 radians.
The largest changes of required phase values across successive meshes are
0.024735, 0.005939, and 0.001089 radians, also converging. The program compares
these after allowing only one common 2pi offset per generator.

## 4. A branch-cut stress test on the SAME lattice model

After SVD fixing, consider the legal smooth nonperiodic gauge

```
V'(k) = V(k) exp(i chi(k)/r)
chi(k) = 0.35 kx^2 + 0.23 ky kz + 0.4 kz.
```

The occupied projector and Hamiltonian are unchanged. This frame is smooth,
though it need no longer satisfy the original parallel-transport condition.
The determinant phase changes exactly by

```
bg'(k) = bg(k) exp(i [chi(g^-1 k)-chi(k)]).
```

For efficiency the program applies this exact sewing transformation without
building a second full frame array. It then unwraps bg' from scratch, checks
ALL edges, compares with the known exact lift up to one global 2pi offset,
and recomputes Eq. (39). The finest exact-lift error is below 9e-15 radians.
The reduced invariants are unchanged. At k0=0, the lifted raw integers become
(8,-4), still (0,0) mod 4. Using independent principal arguments instead gives
(1,0) there: a concrete wrong topological answer caused by discarding branches.
`continuous_phase.png` shows the principal jumps and the continuous lift.

## Outputs and limitations

- symmetry_audit.json: correct and deliberately wrong units, affine/group checks.
- gap_search.json: independent numerical minimum searches for the chosen filling.
- reference_rank2_gap_witness.json: reference two-band touching.
- convergence.csv: gaps, all-direction frame steps/overlaps, sewing/lift diagnostics.
- phase_value_convergence.csv: required-point lifted-phase changes under refinement.
- phase_terms_n*.csv and stress_phase_terms_n*.csv: all six terms of each invariant.
- invariants_n*.json: raw integer, residual, and modulo-4 result for each base point.
- fields_n*.npz: reusable lifted phases, grid axes and transverse frame cuts.
- gauge_convergence.png, continuous_phase.png: visual diagnostics.
- summary.json: final result and convergence flags.

A passing integer check alone is insufficient. Inspect the gap, frame
convergence, phase residuals, mesh-dependent phase values, and gauge stress
check together. This example validates the workflow for a trivial gapped
lattice phase; it does not establish a nontrivial phase at a gapless filling.
No periodicity is imposed on the frame or lifted phase.

References: supplied CZ_didicosm.py and cohomology note, Eqs. (36),(39);
Soluyanov and Vanderbilt, Phys. Rev. B 85, 115415 (2012), Appendix A,
https://doi.org/10.1103/PhysRevB.85.115415 (SVD parallel transport).
