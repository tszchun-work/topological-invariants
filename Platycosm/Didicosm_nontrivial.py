"""Four-band P2_1 2_1 2_1 models with odd Z4 invariants.

Run: python odd_didicosm.py --out results
Dependencies: numpy (matplotlib only for the optional figure).
No notebook, other project modules, or downloaded files are needed.

The algebraic method diagonalizes an open 3D box, uses SVD parallel
transport, lifts sewing determinant phases and checks EVERY mesh edge.
The independent Berry method diagonalizes its own surfaces/paths and
uses polar/SVD links and physical endpoint sewing. Phases in cycles for
algebra; phases/fluxes in radians for Berry. The two notebook coordinate
conventions obey berry_class = (algebra_class[0], -algebra_class[1]) mod 4.
"""
from pathlib import Path
import argparse
import csv
import itertools
import json
import time
import numpy as np

PI = np.pi
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1., -1.]).astype(complex)
I4 = np.eye(4, dtype=complex)
XI, YI, ZI = [np.kron(p, I) for p in (X, Y, Z)]
IX, IY, IZ = [np.kron(I, p) for p in (X, Y, Z)]
XX = np.kron(X, X)
RY, TY = np.array([-1, 1, -1]), PI*np.array([1, 1, 0])
RZ, TZ = np.array([-1, -1, 1]), PI*np.array([0, 1, 1])


def sy(k): return np.asarray(k)*RY+TY

def sz(k): return np.asarray(k)*RZ+TZ

def sy_inv(k): return (np.asarray(k)-TY)*RY

def sz_inv(k): return (np.asarray(k)-TZ)*RZ

def adj(a): return np.swapaxes(a.conj(), -1, -2)


def scalar_dispersion(k):
    """Invariant scalar with EXACTLY the required affine isometry group.

    The proof from its Fourier support is in README.md. |h| <= 28/100.
    It removes unwanted spatial symmetries without changing eigenvectors.
    """
    x, y, z = np.moveaxis(np.asarray(k), -1, 0)
    return (np.cos(2*x)+2*np.cos(2*y)+3*np.cos(2*z)
            +4*np.cos(x)*np.sin(y)+5*np.cos(y)*np.sin(z)
            +6*np.cos(z)*np.sin(x)+7*np.cos(x)*np.cos(y)*np.cos(z))/100


def make_model(kind='xy', epsilon=0.25, reverse=False):
    """Return (ham, UY, UZ), using the SAME affine screw actions for all kinds.

    At epsilon=0 the ground vector is w(k_a) tensor w(k_b),
    w(t)=(exp(it/2),exp(-it/2))/sqrt(2).
    For |epsilon|<0.72 all three indirect gaps have a positive proven bound.
    reverse=True returns -H with the SAME symmetry matrices.
    """
    if kind == 'xy':
        ia, ib, ic = 0, 1, 2
        uy, uz, sine_matrix = -np.kron(Y, Z), -np.kron(X, Y), ZI
    elif kind == 'xz':
        ia, ib, ic = 0, 2, 1
        uy, uz, sine_matrix = -np.kron(Y, X), np.kron(X, Z), IZ
    elif kind == 'yz':
        ia, ib, ic = 1, 2, 0
        uy, uz, sine_matrix = np.kron(Z, X), -np.kron(Y, Z), ZI
    else:
        raise ValueError('kind must be xy, xz or yz')

    def ham(k):
        k = np.asarray(k, float)
        a, b, c = k[..., ia], k[..., ib], k[..., ic]
        h = (-np.cos(a)[..., None, None]*XI+np.sin(a)[..., None, None]*YI
             -2*np.cos(b)[..., None, None]*IX+2*np.sin(b)[..., None, None]*IY
             +epsilon*(np.cos(c)[..., None, None]*XX
                       +np.sin(c)[..., None, None]*sine_matrix)
             +scalar_dispersion(k)[..., None, None]*I4)
        return -h if reverse else h

    return ham, uy, uz


# Primary model: use m4(k), UY, UZ directly in the existing notebook.
m4, UY, UZ = make_model()


def symmetry_audit(ham, uy, uz, seed=473):
    k = np.random.default_rng(seed).uniform(-3*PI, 3*PI, (257, 3))
    h = ham(k)
    norm = lambda a: float(np.max(np.linalg.norm(a, axis=(-2, -1))))
    result = dict(hermiticity=norm(h-adj(h)),
                  sy_covariance=norm(ham(sy(k))-uy@h@adj(uy)),
                  sz_covariance=norm(ham(sz(k))-uz@h@adj(uz)),
                  uy_unitarity=norm(adj(uy)@uy-I4), uz_unitarity=norm(adj(uz)@uz-I4),
                  uy_square=norm(uy@uy-I4), uz_square=norm(uz@uz-I4),
                  commutator=norm(uy@uz-uz@uy))
    for axis in range(3):
        result[f'periodicity_{axis}'] = norm(ham(k+2*PI*np.eye(3)[axis])-h)
    if max(result.values()) > 1e-10:
        raise ValueError(f'Symmetry failed: {result}')
    return result


def trace_symmetry_audit():
    """Numerically audit all 48 signed permutations and 8 half-shifts.

    The accompanying Fourier proof shows why this finite list exhausts
    ALL possible Euclidean affine symmetries of this trace, modulo 2*pi.
    """
    k = np.random.default_rng(391).uniform(-PI, PI, (51, 3))
    reference = scalar_dispersion(k)
    accepted, rejected = [], []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            rotation = np.diag(signs)@np.eye(3)[list(permutation)]
            for shifts in itertools.product((0, 1), repeat=3):
                residual = float(np.max(abs(scalar_dispersion(k@rotation.T+PI*np.array(shifts))-reference)))
                if residual < 1e-12:
                    accepted.append(dict(rotation=rotation.astype(int).tolist(), shift_over_pi=list(shifts), residual=residual))
                else:
                    rejected.append(residual)
    if len(accepted) != 4:
        raise AssertionError('Unexpected extra/missing affine symmetry')
    return dict(accepted_cosets=accepted, rejected_candidates=len(rejected),
                min_rejected_trace_per_band_residual=min(rejected))


def smooth_frame(raw):
    """The notebook's x-then-y-then-z SVD transport, batched across paths."""
    v = raw.copy()
    minimum = 1.
    def align(a, b):
        nonlocal minimum
        l, s, rh = np.linalg.svd(adj(a)@b)
        minimum = min(minimum, float(s.min()))
        if s.min() < 1e-9:
            raise ValueError('Singular occupied overlap')
        return b@adj(rh)@adj(l)
    for i in range(1, len(v)):
        v[i, 0, 0] = align(v[i-1, 0, 0], v[i, 0, 0])
    for j in range(1, v.shape[1]):
        v[:, j, 0] = align(v[:, j-1, 0], v[:, j, 0])
    for k in range(1, v.shape[2]):
        v[:, :, k] = align(v[:, :, k-1], v[:, :, k])
    return v, minimum


def lift_phase(z, tol=1e-7):
    if not np.all(np.isfinite(z)) or np.any(abs(z) < 1e-12):
        raise ValueError('Invalid sewing determinant')
    z = z/abs(z)
    p = np.angle(z)/(2*PI)
    for axis in range(z.ndim):
        p = np.unwrap(p, axis=axis, period=1.)
    residuals, steps = [], []
    for axis in range(z.ndim):
        a = np.take(z, range(z.shape[axis]-1), axis=axis)
        b = np.take(z, range(1, z.shape[axis]), axis=axis)
        delta = np.angle(b*a.conj())/(2*PI)
        residuals.append(float(np.max(abs(np.diff(p, axis=axis)-delta))))
        steps.append(float(np.max(abs(delta))))
    if max(residuals) > tol:
        raise ValueError(f'Phase lift failed on grid edges: {residuals}')
    if max(steps) > 0.45:
        raise ValueError(f'Phase increments too close to branch cut: {steps}')
    return p, dict(all_edge_mismatch_cycles=residuals, max_step_cycles=steps,
                   reexponentiation_error=float(np.max(abs(np.exp(2j*PI*p)-z))))


def grid_index(k, lower, n, size):
    q = (np.asarray(k)/PI-lower)*n
    idx = np.rint(q).astype(int)
    if np.max(abs(q-idx)) > 1e-7 or idx.min() < 0 or idx.max() >= size:
        raise ValueError('Momentum off grid or outside the open box')
    return tuple(np.moveaxis(idx, -1, 0))


def integer_result(value, tol=1e-6):
    value = np.asarray(value)
    integer = np.rint(value).astype(int)
    residual = abs(value-integer)
    if not np.all(np.isfinite(value)) or residual.max() > tol:
        raise ValueError(f'Invariant not resolved to integer: {value}')
    return dict(raw=value.tolist(), integer=integer.tolist(),
                classes=(integer % 4).tolist(), residual=residual.tolist())


def didicosm_algebra(ham=m4, uy=UY, uz=UZ, nocc=1, n=8, random_gauge_seed=None):
    if n < 2 or n % 2:
        raise ValueError('n must be positive even, at least 2')
    if nocc not in (1, 2, 3):
        raise ValueError('nocc must be 1,2,3')
    axes = np.linspace(-2*PI, 2*PI, 4*n+1)
    kmesh = np.stack(np.meshgrid(axes, axes, axes, indexing='ij'), axis=-1)
    energies, eigvec = np.linalg.eigh(ham(kmesh))
    gaps = dict(direct_sampled=float(np.min(energies[..., nocc]-energies[..., nocc-1])),
                indirect_sampled=float(np.min(energies[..., nocc])-np.max(energies[..., nocc-1])))
    del kmesh, energies
    if gaps['direct_sampled'] < 1e-7:
        raise ValueError('Sampled occupied gap closed')
    raw = eigvec[..., :nocc].copy()
    del eigvec
    if random_gauge_seed is not None:
        rng = np.random.default_rng(random_gauge_seed)
        matrices = (rng.standard_normal(raw.shape[:-2]+(nocc, nocc))
                    +1j*rng.standard_normal(raw.shape[:-2]+(nocc, nocc)))
        rotations, _ = np.linalg.qr(matrices)
        raw = raw@rotations
    v, min_s = smooth_frame(raw)
    orth_error = float(np.max(np.linalg.norm(adj(v)@v-np.eye(nocc), axis=(-2, -1))))
    proj_error = max(float(np.max(np.linalg.norm(a@adj(a)-b@adj(b), axis=(-2, -1)))) for a,b in zip(v,raw))
    del raw
    frame_steps, all_singular = [], []
    for axis in range(3):
        a = np.take(v, range(v.shape[axis]-1), axis=axis)
        b = np.take(v, range(1,v.shape[axis]), axis=axis)
        frame_steps.append(float(np.max(np.linalg.norm(b-a, axis=(-2, -1)))))
        all_singular.append(float(np.linalg.svd(adj(a)@b, compute_uv=False).min()))
        del a, b
    pa = np.linspace(-PI, 2*PI, 3*n+1)
    pk = np.stack(np.meshgrid(pa, pa, pa, indexing='ij'), axis=-1)
    phases, sewing_checks = [], []
    for gi, unitary in [(sy_inv, uy), (sz_inv, uz)]:
        a = v[grid_index(pk, -2, n, len(v))]
        b = v[grid_index(gi(pk), -2, n, len(v))]
        sewing = adj(a)@unitary@b
        error = float(np.max(np.linalg.norm(adj(sewing)@sewing-np.eye(nocc), axis=(-2,-1))))
        if error > 1e-7:
            raise ValueError('Nonunitary sewing matrix')
        phase, checks = lift_phase(np.linalg.det(sewing))
        checks['unitarity'] = error
        phases.append(phase)
        sewing_checks.append(checks)
    py, pz = phases
    def p(field, k): return float(field[grid_index(k, -1, n, len(pa))])
    def rel(a, b, ga, gb, gai, gbi, k):
        return (p(a,k)+p(b,gai(k))+p(b,gbi(gai(k)))-p(a,gb(gb(k)))
                +p(b,gb(gb(k)))+p(b,gb(k)))
    # Independent base points test the integer's momentum independence.
    basepoints = [PI*np.array([x,0,0]) for x in (0., .5, 1.)]
    values = [integer_result([rel(py,pz,sy,sz,sy_inv,sz_inv,k),
                              rel(pz,py,sz,sy,sz_inv,sy_inv,k)]) for k in basepoints]
    if any(x['integer'] != values[0]['integer'] for x in values):
        raise ValueError('Integer depends on base point')
    return dict(n=n, nocc=nocc, **values[0], gap=gaps, basepoint_checks=values,
                frame=dict(max_step_by_axis=frame_steps, min_overlap_by_axis=all_singular,
                           min_transport_overlap=min_s, orthonormality_error=orth_error,
                           projector_error=proj_error), sewing=sewing_checks)


def polar_links(a, b):
    l, s, rh = np.linalg.svd(adj(a)@b)
    if s.min() < 1e-9:
        raise ValueError('Singular Berry link')
    return np.linalg.det(l@rh), float(s.min())


def surface_flux(ham, nocc, origin, a, b, N):
    t = np.linspace(0., 1., N+1)
    k = np.array(origin)+t[:,None,None]*np.array(a)+t[None,:,None]*np.array(b)
    v = np.linalg.eigh(ham(k))[1][..., :nocc]
    ux, sx = polar_links(v[:-1, :], v[1:, :])
    uy, sy_ = polar_links(v[:, :-1], v[:, 1:])
    flux = -np.angle(ux[:, :-1]*uy[1:, :]*ux[:, 1:].conj()*uy[:-1, :].conj())
    return float(flux.sum()), dict(max_abs_flux=float(abs(flux).max()),
                                  min_overlap=min(sx, sy_))


def loop_phase(ham, nocc, start, end, closure, N):
    v = np.linalg.eigh(ham(np.linspace(start, end, N+1)))[1][..., :nocc]
    target = closure@v[0]
    error = float(np.linalg.norm(target@adj(target)-v[-1]@adj(v[-1])))
    if error > 1e-7:
        raise ValueError('Endpoint occupied subspaces do not match under closure')
    links, s = polar_links(v[:-1], v[1:])
    closing, sc = polar_links(v[-1], target)
    phase = -float(np.angle(np.prod(links)*closing))
    return phase, dict(min_overlap=min(s,sc), endpoint_projector_error=error)


def didicosm_flux(ham=m4, uy=UY, uz=UZ, nocc=1, N=24):
    f1, d1 = surface_flux(ham,nocc,[-PI,-PI/2,-PI],[PI,PI,0],[0,0,2*PI],N)
    f2, d2 = surface_flux(ham,nocc,[-PI/2,-PI,-PI],[0,2*PI,0],[PI,0,PI],N)
    b1, l1 = loop_phase(ham,nocc,[0,PI/2,0],[0,PI/2,PI],uz,4*N)
    b2, l2 = loop_phase(ham,nocc,[PI/2,0,0],[PI/2,PI,0],uy,4*N)
    raw = [f1/(2*PI)-2*b1/PI, f2/(2*PI)+2*b2/PI]
    # Coarse values are retained with their residual; final convergence is checked below.
    result = integer_result(raw, tol=5e-3)
    mapped = [result['classes'][0], (-result['classes'][1]) % 4]
    return dict(N=N, nocc=nocc, **result, algebra_coordinates=mapped,
                F41=f1, F42=f2, B41=b1, B42=b2,
                surfaces=[d1,d2], paths=[l1,l2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='results')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = dict(model='Four-band didicosm', epsilon=.25,
                   proven_bounds=dict(all_direct_gaps=1.5, all_indirect_gaps=.94),
                   trace_symmetry_audit=trace_symmetry_audit(), runs=[], failures=[])
    configurations = [('xy',1,False), ('xz',1,False), ('yz',1,False),
                      ('xy',2,False), ('xy',3,False), ('xy',1,True)]
    for kind, nocc, reverse in configurations:
        label = f'{kind}_r{nocc}'+('_negative' if reverse else '')
        ham, uy, uz = make_model(kind, reverse=reverse)
        record = dict(label=label, kind=kind, nocc=nocc, reverse=reverse,
                      symmetry=symmetry_audit(ham,uy,uz), algebra=[], berry=[])
        grids = (4,8,12,16,24) if label=='xy_r1' else (8,16)
        for n in grids:
            t = time.time()
            try:
                calculation = didicosm_algebra(ham,uy,uz,nocc,n)
                calculation['seconds'] = time.time()-t
                record['algebra'].append(calculation)
                print(label, 'algebra', n, calculation['raw'], calculation['classes'], flush=True)
            except (ValueError,np.linalg.LinAlgError) as error:
                results['failures'].append(dict(label=label, method='algebra', n=n, error=str(error)))
                print('FAILED', label,n,error,flush=True)
        for N in ((12,24,48,96) if label=='xy_r1' else (24,48,96,192)):
            try:
                calculation = didicosm_flux(ham,uy,uz,nocc,N)
                record['berry'].append(calculation)
                print(label, 'berry', N, calculation['raw'], calculation['classes'], flush=True)
            except (ValueError,np.linalg.LinAlgError) as error:
                results['failures'].append(dict(label=label, method='berry', N=N, error=str(error)))
        if not record['algebra'] or not record['berry']:
            raise RuntimeError(f'No successful computation for {label}')
        if max(record['berry'][-1]['residual']) > 1e-4:
            raise AssertionError('Finest Berry grid has not converged to an integer')
        reference = record['algebra'][-1]['classes']
        for x in record['algebra']:
            if x['classes'] != reference: raise AssertionError('Algebra failed convergence')
        for x in record['berry']:
            if x['algebra_coordinates'] != reference: raise AssertionError('Methods disagree after fixed isomorphism')
        results['runs'].append(record)
        (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    # Directly test gauge independence, including a multiband U(2) rotation.
    results['random_gauge_checks'] = []
    for r in (1,2):
        result = didicosm_algebra(nocc=r,n=8,random_gauge_seed=82)
        reference = next(a for a in results['runs'] if a['label']==f'xy_r{r}')['algebra'][0]['classes']
        assert result['classes'] == reference
        results['random_gauge_checks'].append(dict(nocc=r,classes=result['classes'],max_residual=max(result['residual'])))
    # Analytic solvable limit, numerically checked without supplying its eigenvector.
    ham,uy,uz = make_model(epsilon=0.)
    results['solvable_limit'] = dict(algebra=didicosm_algebra(ham,uy,uz,n=8),
                                    berry=didicosm_flux(ham,uy,uz,N=24))
    assert results['solvable_limit']['algebra']['classes']==[0,3]
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    with (out/'comparison.csv').open('w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['model','nocc','algebra_n','algebra_1','algebra_2','berry_N','berry_1','berry_2','mapped_berry_1','mapped_berry_2','sampled_direct_gap','sampled_indirect_gap'])
        for record in results['runs']:
            a,b = record['algebra'][-1],record['berry'][-1]
            writer.writerow([record['label'],record['nocc'],a['n'],*a['classes'],b['N'],*b['classes'],*b['algebra_coordinates'],a['gap']['direct_sampled'],a['gap']['indirect_sampled']])
    # Plot genuine transverse smoothness and plaquette-resolution diagnostics.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        primary = results['runs'][0]
        fig, axs = plt.subplots(1,2,figsize=(9,3.6),constrained_layout=True)
        for axis,name in enumerate('xyz'):
            axs[0].loglog([a['n'] for a in primary['algebra']],
                          [a['frame']['max_step_by_axis'][axis] for a in primary['algebra']], 'o-',label=name)
        axs[0].set(xlabel=r'$n$ (intervals per $\pi$)',ylabel='Maximum basis step',title='SVD gauge: all three directions')
        axs[0].legend()
        for i in range(2):
            axs[1].loglog([b['N'] for b in primary['berry']],
                          [b['surfaces'][i]['max_abs_flux']/PI for b in primary['berry']], 'o-',label=f'Surface {i+1}')
        axs[1].set(xlabel='Surface divisions N',ylabel=r'Maximum $|\mathrm{flux}|/\pi$',title='Berry plaquette resolution')
        axs[1].legend()
        from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
        for ax,ticks in zip(axs,([4,8,12,16,24],[12,24,48,96])):
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
        fig.savefig(out/'convergence.png',dpi=200)
        plt.close(fig)
    except ImportError:
        pass
    if results['failures']:
        raise RuntimeError('Some runs failed; inspect results.json before accepting them')
    print('All tests passed. Results:',out.resolve(),flush=True)


if __name__=='__main__':
    main()
