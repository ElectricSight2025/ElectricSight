import numpy as np
import cvxpy as cp
from pyeit.eit.base import EitBase

class PDIPM_TV(EitBase):
    def __init__(self, mesh, protocol):
        super().__init__(mesh, protocol)
        self.lamb = 0.01
        self.p = 1.0
        self.method = "PDIPM"

    def setup(self, lamb=0.00001, p=1.0, method="PDIPM"):
        print("PDIPM_TV setup() called!")
        self.lamb = lamb
        self.p = p
        self.method = method

        #计算J矩阵
        self.Jac = self.jacobian()

    def _compute_h(self):
        # TV算法不需要 sensitivity matrix H
        return None

    def solve(self, v1, v0, normalize=False, log_scale=False):
        ds = v1 - v0
        J = self.Jac

        n_elem = J.shape[1]
        x = cp.Variable(n_elem)

        # 定义 TV范数 (L1梯度范数)
        tv_norm = cp.tv(x)

        # 定义优化问题
        objective = cp.Minimize(cp.sum_squares(J @ x - ds) + self.lamb * tv_norm)

        prob = cp.Problem(objective)
        prob.solve(solver=cp.SCS, verbose=False)  # SCS支持TV问题，速度较快

        return x.value
