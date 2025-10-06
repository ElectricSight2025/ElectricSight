# 文件: pyeit/eit/tv_pdipm_eidors.py

from pyeit.eit.base import EitBase
import numpy as np
import cvxpy as cp
from scipy.sparse import lil_matrix

class Eidors_TV(EitBase):
    def __init__(self, mesh, protocol):
        super().__init__(mesh, protocol)

    def setup(self, alpha1=1e-5, alpha2=1e-7):  # alpha1 全局平滑 初始-5 越大越平滑 越小细节越多  alpha2越大强化边缘保留1e-7以上 1e-9以下边缘过度平滑 初始-8
        self.alpha1 = alpha1  # Tikhonov
        self.alpha2 = alpha2  # TV权重
        self.J, self.v0 = self.fwd.compute_jac()
        self.el2no = self.mesh.element
        self.G = self._build_tv_operator(self.el2no)
        self.is_ready = True

    def _normalize(self, x):
        mean = np.mean(x)
        std = np.std(x) + 1e-8
        return (x - mean) / std
    
    def _compute_h(self, J=None, p=None, lamb=None, method=None):
        return None

    def _build_tv_operator(self, el2no):
        """
        完全复刻 EIDORS 的 TV_operator_2D
        """
        ne = el2no.shape[0]
        G = lil_matrix((0, ne))
        for i in range(el2no.shape[1]):
            for j in range(i+1, el2no.shape[1]):
                shared_node = (el2no[:,i], el2no[:,j])
                rows = []
                for k in range(ne):
                    nodes_k = el2no[k]
                    if shared_node[0][k] in nodes_k and shared_node[1][k] in nodes_k:
                        row = np.zeros(ne)
                        row[k] = 1
                        for t in range(ne):
                            if t != k and (shared_node[0][t] in el2no[t] and shared_node[1][t] in el2no[t]):
                                row[t] = -1
                                break
                        rows.append(row)
                if rows:
                    G = lil_matrix(np.vstack([G.toarray()]+rows))
        return G.tocsr()

    def solve(self, v1, v0, normalize=True, log_scale=False,**kwargs):
        ds = v1 - v0
        J = self.J
        G = self.G

        x = cp.Variable(J.shape[1])

        data_fidelity = cp.sum_squares(J @ x - ds)
        tv_term = cp.norm1(G @ x)
        l2_term = cp.sum_squares(x)

        objective = cp.Minimize(data_fidelity + self.alpha2 * tv_term + self.alpha1 * l2_term)
        prob = cp.Problem(objective)
        prob.solve(solver=cp.SCS, verbose=False, max_iters=1000)
        x_rec = x.value

        if normalize:
            return self._normalize(x_rec)
        else:
            return x.value

