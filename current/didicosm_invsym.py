from math import *
import numpy as np
import scipy.linalg as la
import cmath


# ==================tools ==================

def path(nodes, trans=[0, 0, 0], precision=100):
    dim = len(nodes[0])
    nodes = np.array(nodes) + np.array(trans[:dim])
    out_path = [[nodes[0][i] for i in range(dim)]]
    segment_num = nodes.shape[0] - 1
    for i in range(segment_num):
        direction = [(nodes[i + 1][j] - nodes[i][j]) / precision for j in range(dim)]
        for t in range(1, precision + 1, 1):
            out_path.append([direction[j] * t + nodes[i][j] for j in range(dim)])
    return out_path


def get_occupied_bands(kpoint, ham, n):
    ham0 = ham(kpoint)
    _, eigvec = la.eigh(ham0)
    vector = []
    for i in np.arange(0, n, 1):
        vector.append(eigvec[:, i])
    return vector


def wl_loop(ham, gap, nodes, translation=np.array([0, 0, 0]), N=200):
    dim = len(nodes[0])
    loop = np.array(path(nodes=nodes, trans=translation, precision=N))
    k_node = np.array(nodes) + translation[:dim]
    knum = N * (k_node.shape[0] - 1)
    vec_array = []
    for t in range(knum):
        vec = get_occupied_bands(loop[t], ham, n=gap)
        vec_array.append(vec)
    vec_array.append(vec_array[0])
    Wl = 1
    for i0 in range(knum):
        W = np.zeros((gap, gap), dtype="complex")
        for i in range(gap):
            for j in range(gap):
                W[i][j] = np.dot(
                    vec_array[i0 + 1][i].transpose().conj(),
                    vec_array[i0][j],
                )
        Wl = np.dot(W, Wl)
    return Wl


def berry_phase(ham, gap, nodes, translation=np.array([0, 0, 0]), **kwargs):
    b_min = kwargs.get("b_min", 0)
    precision = kwargs.get("precision", 201)
    W_l = wl_loop(ham, gap, nodes, translation=translation, N=precision)
    angle = (cmath.log(la.det(W_l)) / 1j).real
    return (angle - b_min - 0.0001) % (2 * np.pi) + b_min + 0.0001


def berry_curvature(ham, gap, ks: np.ndarray,
                    dirc1: np.ndarray, dirc2: np.ndarray):
    if dirc1.shape[0] > 2:
        s = la.norm(np.cross(dirc1, dirc2))
    else:
        s = np.sqrt(dirc1 @ dirc1) * np.sqrt(dirc2 @ dirc2)

    Ham0 = ham(ks)
    _, evc = la.eigh(Ham0)
    Ham_dk1 = ham(ks + dirc1)
    _, evc_dk1 = la.eigh(Ham_dk1)
    Ham_dk2 = ham(ks + dirc2)
    _, evc_dk2 = la.eigh(Ham_dk2)
    Ham_dk1_dk2 = ham(ks + dirc1 + dirc2)
    _, evc_dk1_dk2 = la.eigh(Ham_dk1_dk2)

    dot_matrix = np.dot(evc[:, :gap].T.conj(), evc_dk1[:, :gap])
    det1 = la.det(dot_matrix)

    dot_matrix = np.dot(evc_dk1[:, :gap].T.conj(), evc_dk1_dk2[:, :gap])
    det2 = la.det(dot_matrix)

    dot_matrix = np.dot(evc_dk1_dk2[:, :gap].T.conj(), evc_dk2[:, :gap])
    det3 = la.det(dot_matrix)

    dot_matrix = np.dot(evc_dk2[:, :gap].T.conj(), evc[:, :gap])
    det4 = la.det(dot_matrix)

    det_value = (
        (det1 / np.abs(det1))
        * (det2 / np.abs(det2))
        * (det3 / np.abs(det3))
        * (det4 / np.abs(det4))
    )
    berry_curv = np.log(det_value) * 1j / s
    return berry_curv, s


def integral_berry_curvature(ham, gap,
                             kpoint: np.ndarray,
                             dirc1_max: np.ndarray,
                             dirc2_max: np.ndarray,
                             precision=51):
    """
    在由 kpoint, dirc1_max, dirc2_max 张成的平行四边形上积分 Berry 曲率。
    k = kpoint + t1*(dirc1_max - kpoint) + t2*(dirc2_max - kpoint)
    t1,t2 ∈ [0,1]
    """
    integ = 0
    dirc1, dirc2 = (dirc1_max - kpoint) / precision, (dirc2_max - kpoint) / precision
    for k1 in range(precision):
        for k2 in range(precision):
            k_mesh = kpoint + k1 * dirc1 + k2 * dirc2
            b, s = berry_curvature(ham, gap, k_mesh, dirc1, dirc2)
            integ += b * s
    return integ


class Ham:
    def __init__(self, ham: object, **kwargs) -> None:
        """
        ham: 函数 ham(ks) -> Hamiltonian 矩阵
        dim: k 空间维数
        orb: 每个原胞的轨道数（能带数）
        precision: 采样精度默认值
        """
        self.__ham = ham
        self.__dim = kwargs.get("dim", 3)
        self.__orb = kwargs.get("orb", 1)
        self.__p = kwargs.get("precision", 201)

    def energy_spec(self, ks):
        eig, _ = la.eigh(self.__ham(ks))
        return eig

    def energy_gap(self, gap: int, **kwargs):
        assert 0 < gap < self.__orb
        precision = kwargs.get("precision", self.__p)
        ks = np.linspace(-np.pi, np.pi, precision)
        ene_gap = []
        for k1 in ks:
            for k2 in ks:
                for k3 in ks:
                    eig = self.energy_spec([k1, k2, k3])
                    ene_gap.append(eig[gap] - eig[gap - 1])
        return np.array(ene_gap).min()

    def berry_phase(self, gap, nodes, translation=np.array([0, 0, 0]), **kwargs):
        precision = kwargs.get("precision", self.__p)
        return berry_phase(
            self.__ham,
            gap=gap,
            nodes=nodes,
            translation=translation,
            precision=precision,
            **kwargs,
        )

    def berry_curvature(self, gap, kpoint, dirc1, dirc2):
        kpoint = np.array(kpoint)
        dirc1 = np.array(dirc1)
        dirc2 = np.array(dirc2)
        return berry_curvature(self.__ham, gap, kpoint, dirc1, dirc2)

    def integral_berry_curvature(self, gap, kpoint, dirc1_max, dirc2_max, precision=101):
        kpoint = np.array(kpoint)
        dirc1_max = np.array(dirc1_max)
        dirc2_max = np.array(dirc2_max)
        return integral_berry_curvature(
            self.__ham,
            gap,
            kpoint,
            dirc1_max,
            dirc2_max,
            precision=precision,
        )


# ================== 具体 didicosm 哈密顿量及拓扑数 ==================

tx = 0.25
Tx = 1
ty = 1
Ty = 1
tz = 0.5
Tz = 2
txy = 1
M = 1.5
delta = 0.1
lamb = 0.5

# Define matrix representation of symmetry
U_sy = np.array([[0, 0, 0, 0, 0, 1, 0, 0],
                 [0, 0, 0, 0, 1, 0, 0, 0],
                 [0, 0, 0, 0, 0, 0, 0, 1],
                 [0, 0, 0, 0, 0, 0, 1, 0],
                 [0, 1, 0, 0, 0, 0, 0, 0],
                 [1, 0, 0, 0, 0, 0, 0, 0],
                 [0, 0, 0, 1, 0, 0, 0, 0],
                 [0, 0, 1, 0, 0, 0, 0, 0]], dtype=complex)

U_sz = np.array([[0, 0, 1, 0, 0, 0, 0, 0],
                 [0, 0, 0, 1, 0, 0, 0, 0],
                 [1, 0, 0, 0, 0, 0, 0, 0],
                 [0, 1, 0, 0, 0, 0, 0, 0],
                 [0, 0, 0, 0, 0, 0, 1, 0],
                 [0, 0, 0, 0, 0, 0, 0, 1],
                 [0, 0, 0, 0, 1, 0, 0, 0],
                 [0, 0, 0, 0, 0, 1, 0, 0]], dtype=complex)

U_sysz = U_sy @ U_sz

# Set Hermitian perturbation matrices
p0 = np.array([[1, 0], [0, 1]], dtype=complex)
p1 = np.array([[0, 1], [1, 0]], dtype=complex)
p2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
p3 = np.array([[1, 0], [0, -1]], dtype=complex)
M_x = np.kron(np.kron(p1, p0), p0)
M_y = np.kron(np.kron(p2, p0), p0)
M_z = np.kron(np.kron(p3, p0), p0)
M_cx = np.kron(np.kron(p0, p1), p0)
M_cy = np.kron(np.kron(p0, p2), p0)
M_cz = np.kron(np.kron(p0, p3), p0)

def generate_robust_breaking_term(kx, ky, kz, delta=delta, lamb=lamb):
    """
    Generates a guaranteed non-zero perturbation.
    - Sines (odd in k) break Inversion.
    - Cosines (even in k) maintain mass to avoid gap closing.
    - Complex entries break Time-Reversal to lift band degeneracy.
    """
    def H_seed(x, y, z):
        # return (np.sin(x)*M_x + np.sin(y)*M_y + np.sin(z)*M_z + 
        #         np.cos(x)*M_cx + np.cos(y)*M_cy + np.cos(z)*M_cz)
        return np.sin(x)*M_x + lamb*(np.sin(y)*M_y + np.sin(z)*M_z +
               np.cos(x)*M_cx + np.cos(y)*M_cy + np.cos(z)*M_cz)
               

    # Group Averaging over M9 point group
    H_pert = H_seed(kx, ky, kz)
    H_pert += U_sy @ H_seed(-kx + np.pi, ky + np.pi, -kz) @ U_sy.conj().T
    H_pert += U_sz @ H_seed(-kx, -ky + np.pi, kz + np.pi) @ U_sz.conj().T
    H_pert += U_sysz @ H_seed(kx + np.pi, -ky, -kz - np.pi) @ U_sysz.conj().T

    return delta * (H_pert / 4.0)

def ham(ks, break_sym=True):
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

    if break_sym:
        # Add the properly symmetrized breaking term
        V_break = generate_robust_breaking_term(kx, ky, kz, delta=delta, lamb=lamb)
        H += V_break

    return H


# 创建模型
model = Ham(ham, orb=8, dim=3)


def z41(gap=1):
    F = model.integral_berry_curvature(
        gap=gap,
        kpoint=[-np.pi / 2, -np.pi, -np.pi],
        dirc1_max=[-np.pi / 2, np.pi, -np.pi],
        dirc2_max=[np.pi / 2, -np.pi, 0],
    )
    berry = model.berry_phase(
        gap=gap,
        nodes=[[np.pi / 2, 0, 0], [np.pi / 2, np.pi, 0]],
    )
    return (F / (2 * np.pi) + 2 * berry / np.pi).real


def z42(gap=1):
    F = model.integral_berry_curvature(
        gap=gap,
        kpoint=[-np.pi, -np.pi / 2, -np.pi],
        dirc1_max=[0, np.pi / 2, -np.pi],
        dirc2_max=[-np.pi, -np.pi / 2, np.pi],
    )
    berry = model.berry_phase(
        gap=gap,
        nodes=[[0, np.pi / 2, 0], [0, np.pi / 2, np.pi]],
    )
    return (F / (2 * np.pi) - 2 * berry / np.pi).real


if __name__ == "__main__":
    print(f'The parameters are: tx={tx}, Tx={Tx}, ty={ty}, Ty={Ty}, tz={tz}, Tz={Tz}, txy={txy}, M={M}, delta={0.1}, lambda={0.5}')
    for g in [1, 2, 3, 4, 5, 6, 7]:
        gap_value = model.energy_gap(gap=g, precision=10)
        print(
            f"gap={g}--gap_value:{gap_value:.2f} || z41:{z41(gap=g):.2f} || z42:{z42(gap=g):.2f}"
        )
