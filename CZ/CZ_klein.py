 from math import *
import numpy as np
import scipy.linalg as la
import cmath


# ==================tools ==================

def path(nodes, trans=[0, 0, 0], precision=100):
    """
    nodes: k 空间路径节点列表
    trans: 平移向量
    precision: 采样精度
    return: 离散化路径点列表
    """
    dim = len(nodes[0])
    nodes = np.array(nodes) + np.array(trans[:dim])
    out_path = [[nodes[0][i] for i in range(dim)]] # start point
    segment_num = nodes.shape[0] - 1
    for i in range(segment_num):
        direction = [(nodes[i + 1][j] - nodes[i][j]) / precision for j in range(dim)] # inf small direction along each segment
        for t in range(1, precision + 1, 1):
            out_path.append([direction[j] * t + nodes[i][j] for j in range(dim)]) # end point included
    return out_path # data point = precision + 1 (for one segment)


def get_occupied_bands(kpoint, ham, n):
    """
    n: 计算前 n 个能带对应的本征向量
    return: 本征向量列表
    """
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
    knum = N * (k_node.shape[0] - 1) # sample number between each node + (number of nodes - 1)
    vec_array = []
    for t in range(knum):
        vec = get_occupied_bands(loop[t], ham, n=gap)
        vec_array.append(vec)
    vec_array.append(vec_array[0]) # PBC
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
        s = la.norm(np.cross(dirc1, dirc2)) # 计算三维面积
    else:
        s = np.sqrt(dirc1 @ dirc1) * np.sqrt(dirc2 @ dirc2) # 计算二维面积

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
    berry_curv = np.log(det_value) * 1j / s # Berry 曲率, /s 会在积分时抵消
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
        self.__dim = kwargs.get("dim", 3) # 储存维数，默认为3维
        self.__orb = kwargs.get("orb", 1) # 储存轨道数，默认为1
        self.__p = kwargs.get("precision", 201) # 储存采样精度，默认为201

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
    

# ================== 具体 second amphidicosm 哈密顿量及拓扑数 ==================

def ham(ks): # A function of kx, ky and parameters
    
    t11x, t12x, t21x, t22x, t1y, t2y, e, l = 1, 3.5, 3.5, 1, 2, 1.5, 1, 1 # nontrivial in 2nd and 3rd
    # t11x, t12x, t21x, t22x, t1y, t2y, e, l = 1, 1, 3.5, 1.7, 2, 1.5, 0.6, 0 # trivial in all
    # t11x, t12x, t21x, t22x, t1y, t2y, e, l = 2, 3, 1, 0.5, 1.5, 0.8, 1, 0 # nontrivial in 3rd
    # t11x, t12x, t21x, t22x, t1y, t2y, e, l = 0.7, 0.7, 1, 1, 2, 3, 1, 0 # strange
    # t11x, t12x, t21x, t22x, t1y, t2y, e, l = 0.8, 0.8, 3.3, 1, 2, 1.5, 1, 0 # trivial in all
    # t11x, t12x, t21x, t22x, t1y, t2y, e, l = 1.5, 0.5, 2, 3, 3, 2, 1, 0 # nontrivial in 1st

    kx, ky = ks[0], ks[1]

    # First neighbour hopping terms
    q1x = t11x + t12x * np.exp(1j * kx)
    q2x = t21x + t22x * np.exp(1j * kx)
    qpy = t1y + t2y * np.exp(1j * ky)
    qmy = t1y - t2y * np.exp(1j * ky)
    H_0 = np.array([[e, q1x.conjugate(), qpy.conjugate(), 0],
                    [q1x, e, 0, qmy.conjugate()],
                    [qpy, 0, -e, q2x.conjugate()],
                    [0, qmy, q2x, -e]])
    
    # Second neighbour hopping 
    p1 = np.array([[0, 1], [1, 0]])
    p2 = np.array([[0, -1j], [1j, 0]])
    H_1 = l * (np.cos(ky) * np.kron(p1, p2) + np.sin(ky) * np.kron(p2, p2))

    return H_0 + H_1


# 创建模型
model = Ham(ham, orb=4, dim=2)

def z2(gap=1):
    F = model.integral_berry_curvature(
        gap=gap,
        kpoint=[-np.pi, -np.pi],
        dirc1_max=[-np.pi, 0],
        dirc2_max=[np.pi, -np.pi],
    )
    berry = model.berry_phase(
        gap=gap,
        nodes=[[np.pi, 0], [-np.pi, 0]],
    )

    print(F / (2 * np.pi))
    print(berry / np.pi)
    
    return (F / (2 * np.pi) + berry / np.pi).real

U_lx = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
U_gx = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])

def z2_phase(gap=1):
    phi_1 = model.symmetry_phase(
        gap=gap,
        nodes=[[np.pi, 0], [-np.pi, 0]],
        U = U_lx
    )
    phi_2 = model.symmetry_phase(
        gap=gap,
        nodes=[[np.pi, 0], [-np.pi, -np.pi]],
        U = U_gx
    )
    phi_3 = model.symmetry_phase(
        gap=gap,
        nodes=[[np.pi, -np.pi], [-np.pi, -np.pi]],
        U = U_lx
    )
    phi_4 = model.symmetry_phase(
        gap=gap,
        nodes=[[-np.pi, 0], [np.pi, -np.pi]],
        U = U_gx
    )
    print(phi_1, phi_2, phi_3, phi_4)

    return phi_1 - phi_2 + phi_3 + phi_4

if __name__ == "__main__":
    for g in [1, 2, 3]:
        gap_value = model.energy_gap(gap=g, precision=10)
        print(
            f"gap={g}--gap_value:{gap_value:.2f} || z2:{z2(gap=g):.2f} || z2_phase:{z2_phase(gap=g):.2f}"
        )
