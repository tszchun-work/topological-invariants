import numpy as np
import cmath


# ---------- Hamiltonian and occupied-subspace utilities ----------

def diagonalize(ham, k):
    H = np.asarray(ham(np.asarray(k, dtype=float)), dtype=complex)

    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError("Hamiltonian must be a square matrix.")
    if not np.allclose(H, H.conj().T, atol=1e-10, rtol=1e-10):
        raise ValueError(f"Hamiltonian is not Hermitian at k={k}.")

    return np.linalg.eigh(H)


def occupied_frame(ham, k, nocc):
    energies, vectors = diagonalize(ham, k)

    if not 0 < nocc < len(energies):
        raise ValueError("nocc must be between 1 and nbands - 1.")

    return vectors[:, :nocc]


def overlap_phase(A, B, overlap_tol=1e-8):
    """
    Phase of det(A† B), evaluated using its polar factor.

    A and B contain occupied eigenvectors as columns.
    """
    overlap = A.conj().T @ B
    left, singular_values, right_h = np.linalg.svd(overlap)

    smin = float(singular_values[-1])
    if smin < overlap_tol:
        raise ValueError(
            f"Nearly singular occupied-subspace overlap: smin={smin:.3e}. "
            "Refine the grid and check the subspace gap or endpoint sewing."
        )

    # The positive singular values carry no determinant phase.
    polar = left @ right_h
    phase = np.linalg.slogdet(polar)[0]
    return phase, smin


# ---------- Sampled indirect gap ----------

def sampled_indirect_gaps(ham, precision=50):
    """
    Compute sampled indirect gaps for every filling.

    Assumes the supplied Hamiltonian is 2π-periodic in each coordinate.
    Uses precision**3 points, avoiding duplicate periodic endpoints.
    Stores only running extrema, rather than the entire spectrum.
    """
    if precision < 2:
        raise ValueError("precision must be at least 2.")

    axis = np.linspace(-np.pi, np.pi, precision, endpoint=False)
    nbands = len(np.linalg.eigvalsh(ham([axis[0]] * 3)))

    band_min = np.full(nbands, np.inf)
    band_max = np.full(nbands, -np.inf)
    k_min = np.zeros((nbands, 3))
    k_max = np.zeros((nbands, 3))

    for kx in axis:
        for ky in axis:
            for kz in axis:
                k = np.array([kx, ky, kz])
                energies = np.linalg.eigvalsh(ham(k))

                lower = energies < band_min
                upper = energies > band_max

                band_min[lower] = energies[lower]
                band_max[upper] = energies[upper]
                k_min[lower] = k
                k_max[upper] = k

    results = {}
    for nocc in range(1, nbands):
        results[nocc] = {
            "indirect_gap": float(band_min[nocc] - band_max[nocc - 1]),
            "valence_max": float(band_max[nocc - 1]),
            "conduction_min": float(band_min[nocc]),
            "k_valence_max": k_max[nocc - 1].copy(),
            "k_conduction_min": k_min[nocc].copy(),
            "grid_points": precision**3,
        }

    return results


# ---------- Integrated Berry curvature ----------

def integrated_berry_curvature(
    ham, nocc, origin, endpoint1, endpoint2,
    precision=101, overlap_tol=1e-8
):
    """
    Integrate over:
        k = origin + u*(endpoint1-origin) + v*(endpoint2-origin),
        0 <= u,v <= 1.

    Retains the sign convention of your original code:
        plaquette flux = -arg(product of forward overlaps).

    Only two rows of occupied frames are stored at a time.
    """
    if precision < 1:
        raise ValueError("precision must be positive.")

    origin = np.asarray(origin, float)
    d1 = (np.asarray(endpoint1, float) - origin) / precision
    d2 = (np.asarray(endpoint2, float) - origin) / precision

    if np.linalg.norm(np.cross(d1, d2)) == 0:
        raise ValueError("The integration surface has zero area.")

    def row(i):
        return [
            occupied_frame(ham, origin + i*d1 + j*d2, nocc)
            for j in range(precision + 1)
        ]

    total_flux = 0.0
    max_flux = 0.0
    min_overlap = 1.0
    previous = row(0)

    for i in range(precision):
        following = row(i + 1)

        for j in range(precision):
            corners = (
                previous[j],
                following[j],
                following[j + 1],
                previous[j + 1],
            )

            product = 1.0 + 0.0j
            for a in range(4):
                phase, smin = overlap_phase(
                    corners[a], corners[(a + 1) % 4], overlap_tol
                )
                product *= phase
                min_overlap = min(min_overlap, smin)

            flux = -float(np.angle(product))
            total_flux += flux
            max_flux = max(max_flux, abs(flux))

        previous = following

    return total_flux, {
        "max_abs_plaquette_flux": max_flux,
        "min_overlap_singular_value": min_overlap,
        "diagonalizations": (precision + 1)**2,
    }


# ---------- Berry phase with explicit endpoint identification ----------

def berry_phase(
    ham, nocc, nodes, precision=201,
    end_to_start=None, overlap_tol=1e-8, sewing_tol=1e-7
):
    """
    precision: subdivisions PER segment.

    end_to_start = C is a unitary orbital-space matrix mapping
    a state at the final endpoint to the initial endpoint.

    For an open symmetry-related path, supply C explicitly.
    For a literally closed path, C defaults to the identity.

    Returns a principal Berry phase in radians and diagnostics.
    """
    if precision < 1:
        raise ValueError("precision must be positive.")

    nodes = np.asarray(nodes, float)
    if nodes.ndim != 2 or len(nodes) < 2:
        raise ValueError("Supply at least two momentum nodes.")

    points = [nodes[0]]
    for start, end in zip(nodes[:-1], nodes[1:]):
        points.extend(
            start + (end - start) * (j / precision)
            for j in range(1, precision + 1)
        )

    first = occupied_frame(ham, points[0], nocc)
    previous = first
    product = 1.0 + 0.0j
    min_overlap = 1.0

    for k in points[1:]:
        current = occupied_frame(ham, k, nocc)
        phase, smin = overlap_phase(previous, current, overlap_tol)
        product *= phase
        product /= abs(product)
        min_overlap = min(min_overlap, smin)
        previous = current

    nbands = first.shape[0]

    if end_to_start is None:
        if not np.allclose(nodes[-1], nodes[0], atol=1e-12, rtol=0):
            raise ValueError(
                "This path has distinct endpoints. Supply end_to_start: "
                "the symmetry operator mapping the final frame to the start."
            )
        C = np.eye(nbands, dtype=complex)
    else:
        C = np.asarray(end_to_start, complex)

    if C.shape != (nbands, nbands):
        raise ValueError("Endpoint operator has the wrong shape.")
    if np.linalg.norm(C.conj().T @ C - np.eye(nbands)) > sewing_tol:
        raise ValueError("Endpoint operator is not unitary.")

    # C must map the final occupied subspace onto the initial one.
    mapped_end = C @ previous
    sewing_error = np.linalg.norm(
        mapped_end @ mapped_end.conj().T - first @ first.conj().T
    )
    if sewing_error > sewing_tol:
        raise ValueError(
            f"Endpoint occupied subspaces do not match: {sewing_error:.3e}. "
            "Check the symmetry operator and its convention."
        )

    # Forward closure overlap: V_end† C† V_start.
    phase, smin = overlap_phase(previous, C.conj().T @ first, overlap_tol)
    product *= phase
    min_overlap = min(min_overlap, smin)

    return -float(np.angle(product)), {
        "endpoint_projector_error": float(sewing_error),
        "min_overlap_singular_value": min_overlap,
    }


# ---------- Your two invariant expressions ----------

def didicosm_invariants(
    ham, nocc, closing_41, closing_42,
    surface_precision=101, path_precision=201
):
    """
    closing_41 and closing_42 map each path's END to its START.
    Results are reported both raw and modulo 4.
    """
    pi = np.pi

    F41, surface41 = integrated_berry_curvature(
        ham, nocc,
        origin=[-pi, -pi/2, -pi],
        endpoint1=[0, pi/2, -pi],
        endpoint2=[-pi, -pi/2, pi],
        precision=surface_precision,
    )
    B41, path41 = berry_phase(
        ham, nocc,
        nodes=[[0, pi/2, 0], [0, pi/2, pi]],
        precision=path_precision,
        end_to_start=closing_41,
    )

    F42, surface42 = integrated_berry_curvature(
        ham, nocc,
        origin=[-pi/2, -pi, -pi],
        endpoint1=[-pi/2, pi, -pi],
        endpoint2=[pi/2, -pi, 0],
        precision=surface_precision,
    )
    B42, path42 = berry_phase(
        ham, nocc,
        nodes=[[pi/2, 0, 0], [pi/2, pi, 0]],
        precision=path_precision,
        end_to_start=closing_42,
    )

    raw = np.array([
        F41 / (2*pi) - 2*B41 / pi,
        F42 / (2*pi) + 2*B42 / pi,
    ])

    return {
        "raw": raw,
        "mod4": np.mod(raw, 4),
        "distance_to_integer": np.abs(raw - np.rint(raw)),
        "surface41": surface41,
        "surface42": surface42,
        "path41": path41,
        "path42": path42,
    }


# ---------- Run the indirect-gap calculation ----------

# tx, Tx, ty, Ty, tz, Tz, txy, M = 1, 1, 1, 1, 1, 1, 0.5, 1
# tx, Tx, ty, Ty, tz, Tz, txy, M = 0.5, 0.25, 1, 2, 3, 0.1, 5, 2
tx, Tx, ty, Ty, tz, Tz, txy, M = 1, 1, 1, 1, 1, 1, 0.5, 8


def M9_lattice(ks):
    kx, ky, kz = ks[0], ks[1], ks[2]
    H = np.zeros((8, 8), dtype=complex)
    h1 = np.zeros((4, 4), dtype=complex)
    h2 = np.zeros((4, 4), dtype=complex)
    T = np.zeros((4, 4), dtype=complex)
    h1 = np.array([[M, tx + Tx * cmath.exp(-1j * kx), 0, ty + Ty * cmath.exp(1j * ky)],
                   [tx + Tx * cmath.exp(1j * kx), -M, ty - Ty * cmath.exp(1j * ky), 0],
                   [0, ty - Ty * cmath.exp(-1j * ky), M, tx + Tx * cmath.exp(1j * kx)],
                   [ty + Ty * cmath.exp(-1j * ky), 0, tx + Tx * cmath.exp(-1j * kx), -M]])
    h2 = np.array([[-M, tx - Tx * cmath.exp(-1j * kx), 0, ty + Ty * cmath.exp(1j * ky)],
                   [tx - Tx * cmath.exp(1j * kx), M, ty - Ty * cmath.exp(1j * ky), 0],
                   [0, ty - Ty * cmath.exp(-1j * ky), -M, tx - Tx * cmath.exp(1j * kx)],
                   [ty + Ty * cmath.exp(-1j * ky), 0, tx - Tx * cmath.exp(-1j * kx), M]])
    T = np.array([[tz - Tz * cmath.exp(-1j * kz), 0, 0, 0],
                  [0, tz - Tz * cmath.exp(-1j * kz), 0, 0],
                  [0, 0, tz + Tz * cmath.exp(-1j * kz), 0],
                  [0, 0, 0, tz + Tz * cmath.exp(-1j * kz)]])
    H[0:4, 0:4] = h1
    H[4:8, 4:8] = h2
    H[0:4, 4:8] = T
    H[0, 2] = H[2, 0] = H[1, 3] = H[3, 1] = H[4, 6] = H[6, 4] = H[5, 7] = H[7, 5] = txy
    H[4:8, 0:4] = np.conjugate(H[0:4, 4:8].T)
    return H

gap_precision = 50


# To compute the invariants after specifying the endpoint operators:
UY = np.eye(8)[[5, 4, 7, 6, 1, 0, 3, 2]]
UZ = np.eye(8)[[2, 3, 0, 1, 6, 7, 4, 5]]

from scipy.optimize import minimize, differential_evolution


def search_band23_gap(
    ham,
    nocc=2,
    grid_n=16,
    local_starts=12,
    random_starts=8,
    global_runs=3,
    global_maxiter=400,
    gap_tol=1e-8,
    seed=1234,
):
    """
    Search the full [-pi, pi)^3 domain for min_k [E3(k) - E2(k)].

    Assumes ham is 2*pi periodic in each momentum coordinate.

    gap_tol is an absolute energy tolerance in the Hamiltonian's units.
    A tiny result indicates a candidate crossing, not an exact proof.
    A positive result is not a certified global lower bound.
    """
    if grid_n < 2:
        raise ValueError("grid_n must be at least 2.")

    rng = np.random.default_rng(seed)
    pi = np.pi

    def wrap(k):
        return (np.asarray(k, dtype=float) + pi) % (2*pi) - pi

    def energies_at(k):
        return np.linalg.eigvalsh(ham(wrap(k)))

    # Check the Hamiltonian once before starting.
    H0 = np.asarray(ham(np.zeros(3)), dtype=complex)
    if H0.ndim != 2 or H0.shape[0] != H0.shape[1] or len(H0) < 3:
        raise ValueError("Expected a square Hamiltonian with at least 3 bands.")
    if not np.allclose(H0, H0.conj().T, atol=1e-12, rtol=1e-12):
        raise ValueError("Hamiltonian is not Hermitian at k=0.")

    # Validate the filling.
    if not isinstance(nocc, (int, np.integer)):
        raise ValueError("nocc must be an integer.")
    if not 1 <= nocc < H0.shape[0]:
        raise ValueError("nocc must be between 1 and nbands - 1.")
    
    def gap(k):
        e = energies_at(k)
        return float(e[nocc] - e[nocc-1])

    def periodic_distance(a, b):
        return np.linalg.norm(wrap(np.asarray(a) - np.asarray(b)))

    records = []

    def record(method, k, success=None, message=""):
        k = wrap(k)
        e = energies_at(k)
        item = {
            "method": method,
            "nocc": nocc,
            "k": k,
            "E2": float(e[nocc - 1]),
            "E3": float(e[nocc]),
            "gap": float(e[nocc] - e[nocc-1]),
            "success": success,
            "message": str(message),
        }
        records.append(item)
        return item

    # 1. Coarse scan, without duplicating periodic endpoints.
    axis = np.linspace(-pi, pi, grid_n, endpoint=False)
    points = np.array(
        np.meshgrid(axis, axis, axis, indexing="ij")
    ).reshape(3, -1).T

    print(f"Scanning {len(points)} momentum points...", flush=True)
    gaps = np.array([gap(k) for k in points])
    order = np.argsort(gaps)

    coarse = record("coarse grid", points[order[0]])
    print(
        f"Coarse minimum = {coarse['gap']:.12e}, "
        f"k = {coarse['k']}",
        flush=True,
    )

    # Choose spatially separated low-gap starting points.
    starts = []
    separation = 2*pi / grid_n

    for index in order:
        if len(starts) >= local_starts:
            break
        candidate = points[index]
        if all(
            periodic_distance(candidate, previous) >= separation
            for previous in starts
        ):
            starts.append(candidate.copy())

    # Add random starts so searches are not confined to coarse minima.
    starts.extend(rng.uniform(-pi, pi, size=(random_starts, 3)))

    def refine(k, simplex_step):
        # An explicit simplex avoids extremely small initial steps
        # when one or more momentum coordinates are zero.
        simplex = np.vstack([
            k,
            k + simplex_step*np.array([1., 0., 0.]),
            k + simplex_step*np.array([0., 1., 0.]),
            k + simplex_step*np.array([0., 0., 1.]),
        ])

        # No coordinate bounds are needed: gap() wraps periodically.
        return minimize(
            gap,
            np.asarray(k, dtype=float),
            method="Nelder-Mead",
            options={
                "initial_simplex": simplex,
                "xatol": 1e-11,
                "fatol": 1e-13,
                "maxiter": 5000,
            },
        )

    # 2. Local searches from low-gap and random starting points.
    for i, start in enumerate(starts, 1):
        opt = refine(np.asarray(start), simplex_step=separation/4)
        r = record(
            f"local {i}", opt.x, opt.success, opt.message
        )
        print(
            f"Local {i:2d}/{len(starts)}: "
            f"gap={r['gap']:.12e}, success={opt.success}",
            flush=True,
        )

    # 3. Independent global searches, each followed by local refinement.
    for i in range(global_runs):
        de = differential_evolution(
            gap,
            bounds=[(-pi, pi)] * 3,
            seed=seed + 1000 + i,
            popsize=15,
            maxiter=global_maxiter,
            tol=1e-9,
            atol=1e-12,
            polish=False,
        )
        record(
            f"global {i+1}", de.x, de.success, de.message
        )

        opt = refine(wrap(de.x), simplex_step=0.01)
        r = record(
            f"global {i+1} refined",
            opt.x, opt.success, opt.message,
        )
        print(
            f"Global {i+1}/{global_runs}: "
            f"refined gap={r['gap']:.12e}, "
            f"DE success={de.success}, "
            f"local success={opt.success}",
            flush=True,
        )

    best = min(records, key=lambda r: r["gap"])

    # Distinct low-gap candidates, identified modulo reciprocal periods.
    distinct = []
    for r in sorted(records, key=lambda r: r["gap"]):
        if all(
            periodic_distance(r["k"], q["k"]) > 1e-4
            for q in distinct
        ):
            distinct.append(r)

    print(f"\n========== BAND {nocc}–{nocc+1} GAP SEARCH ==========")
    print(f"Coarse sampled minimum : {coarse['gap']:.15e}")
    print(f"Smallest gap found     : {best['gap']:.15e}")
    print(f"E2                    : {best['E2']:.15e}")
    print(f"E3                    : {best['E3']:.15e}")
    print("k                     :", np.array2string(
        best["k"], precision=15
    ))
    print("k / pi                :", np.array2string(
        best["k"]/pi, precision=15
    ))
    print("Found by              :", best["method"])
    print("Optimizer success     :", best["success"])
    print("Optimizer message     :", best["message"])

    if best["gap"] <= gap_tol:
        print(
            "\nCandidate band touching found within the chosen "
            f"energy tolerance ({gap_tol:.1e})."
        )
        print(
            "An exact crossing versus a tiny avoided crossing "
            "requires further analysis."
        )
    else:
        print(
            "\nNo touching found within the chosen tolerance. "
            "This search does not certify a globally positive gap."
        )

    print("\nLowest distinct candidate locations:")
    for r in distinct[:8]:
        print(
            f"  gap={r['gap']:.12e}, "
            f"k/pi={np.array2string(r['k']/pi, precision=10)}, "
            f"method={r['method']}"
        )

    return {
        "coarse": coarse,
        "best": best,
        "distinct_candidates": distinct,
        "all_searches": records,
        "gap_tol": gap_tol,
    }


# Uses the CURRENT parameter values in your M9_lattice definition.
gap23_results = search_band23_gap(
    M9_lattice,
    nocc=7,
    grid_n=30,
    local_starts=12,
    random_starts=8,
    global_runs=3,
    gap_tol=1e-8,
    global_maxiter=400
)