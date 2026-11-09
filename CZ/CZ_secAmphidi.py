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
    out_path = [[nodes[0][i] for i in range(dim)]]
    segment_num = nodes.shape[0] - 1
    for i in range(segment_num):
        direction = [(nodes[i + 1][j] - nodes[i][j]) / precision for j in range(dim)]
        for t in range(1, precision + 1, 1):
            out_path.append([direction[j] * t + nodes[i][j] for j in range(dim)])
    return out_path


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
    knum = N * (k_node.shape[0] - 1)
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

T_y, T_z, T_xy, T_yz, T_xz, M = 0.5, 0.5, 1, 1, 1, 0.5 # v=0
T_y, T_z, T_xy, T_yz, T_xz, M = 0.5, 0.5, 0.5, 1, 0.7, 0.3 # v=0
T_y, T_z, T_xy, T_yz, T_xz, M = 0.5, 0.5, 0.3, 1, 0.7, 0.1 # v=0

def ham(ks):
    # momentum components
    kx, ky, kz = ks[0], ks[1], ks[2]

    # calculate d-vector components
    d4_x = T_xy * np.sin(kx) * np.sin(ky) + T_yz * np.cos(ky) * np.cos(kz)
    d4_y = T_xy * np.cos(kx) * np.sin(ky) + T_xz * np.cos(2*kx) * np.sin(kz)
    d4_z = M + T_y * np.cos(2*ky) + T_z * np.cos(2*kz)

    # Pauli matrices
    sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
    sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)

    # Hamiltonian
    H = d4_x * sigma_x + d4_y * sigma_y + d4_z * sigma_z

    return H


# 创建模型
model = Ham(ham, orb=2, dim=3)

def z4(gap=1):
    F = model.integral_berry_curvature(
        gap=gap,
        # kpoint=[-np.pi, -np.pi, -np.pi],
        # dirc1_max=[np.pi, -np.pi, -np.pi],
        # dirc2_max=[-np.pi, 0, 0],
        kpoint=[-np.pi, -np.pi, -np.pi],
        dirc1_max=[np.pi, -np.pi, -np.pi],
        dirc2_max=[-np.pi, 0, 0],
    )
    berry = model.berry_phase(
        gap=gap,
        nodes=[[0, 0, 0], [np.pi, 0, 0]],
        # nodes=[[0, -np.pi, -np.pi], [-np.pi, -np.pi, -np.pi]],
    )

    print(F / (2 * np.pi))
    print(berry / np.pi)
    
    return (F / (2 * np.pi) - 2 * berry / np.pi).real

if __name__ == "__main__":
    for g in [1]:
        gap_value = model.energy_gap(gap=g, precision=10)
        print(
            f"gap={g}--gap_value:{gap_value:.2f} || z4:{z4(gap=g):.2f}"
        )
