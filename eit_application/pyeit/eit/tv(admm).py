# 在 pyeit/eit/tv_solver.py

from pyeit.eit.base import EitBase
import numpy as np
import cvxpy as cp
from scipy.sparse import lil_matrix

class TV(EitBase):
    def __init__(self, mesh, protocol):
        super().__init__(mesh, protocol)

    def setup(self, lamb=0.1, p=1.0, method="ADMM"):
        self.lamb = lamb
        self.p = p
        self.method = method
        self.J, self.v0 = self.fwd.compute_jac()   # ⚠️ 保证有 self.J
        self.H = None
        self.is_ready = True
    
    

    def _compute_h(self, J=None, p=None, lamb=None, method=None):  # ⚠️ PyEIT框架强制要求,四个none参数是刚刚添加的 不知道有没有用
        # 不需要真的用这个，可以留空，防止报错
        #self.J, self.v0 = self.fwd.compute_jac()
        return None

    def gradient_neighbor_matrix(self, el2no): #更换平滑矩阵G 第二个版本 到return
        """
        构建局部邻接梯度矩阵 G
        """
        ne = el2no.shape[0]
        G = lil_matrix((ne, ne))

        for i in range(ne):
            nodes_i = el2no[i]
            neighbor_idx = np.unique(np.hstack([np.where(el2no == node)[0] for node in nodes_i]))
            neighbor_idx = neighbor_idx[neighbor_idx != i]  # 去掉自己

            for j in neighbor_idx:
                G[i, j] = -1 / len(neighbor_idx)  # 平均分配梯度
            G[i, i] = 1.0  # 自己是正的

        return G.tocsr()
    
    def solve(self, v1, v0, normalize=False, log_scale=False):
        if not self.is_ready:                                                      #G的第二个版本
            raise RuntimeError("TV solver must call setup() before solve()")       #G的第二个版本
        ds = v1 - v0
        J = self.J
            
        # 构建梯度矩阵 G  以下两行属于第二个版本G
        el2no = self.mesh.element
        G = self.gradient_neighbor_matrix(el2no)    


        #到probe.solvede的部分为梯度
        #def gradient_matrix(ne):
            #G = lil_matrix((2 * ne, ne))
            #for i in range(ne):
            #    G[i, i] = 1
            #    G[i + ne, i] = 1
            #return G.tocsr()

        ##G = gradient_matrix(J.shape[1])  #(##代表这一步是初始的G第0个版本，零散化的那个)

        x = cp.Variable(J.shape[1])

        data_fidelity = cp.sum_squares(J @ x - ds)
        tv_term = cp.norm1(G @ x)
        l2_term = cp.sum_squares(x)

        obj = cp.Minimize(data_fidelity + self.lamb * tv_term + 1e-5 * l2_term)

        prob = cp.Problem(obj)
        prob.solve(solver=cp.SCS, verbose=True, max_iters=1000)

        #以下是不加平滑梯度的解法从x到print部分
        #x = cp.Variable(J.shape[1])
         # Add zero-mean constraint
        #constraints = [cp.sum(x) == 0]
        #obj = cp.Minimize(cp.sum_squares(J @ x - ds) + self.lamb * cp.tv(x))
        #prob = cp.Problem(obj)
        #prob.solve(solver=cp.SCS, verbose=False, max_iters=1000, eps_abs=1e-5, eps_rel=1e-5) #迭代参数设定
        print(f"[TV Solver] Iterations used: {prob.solver_stats.num_iters}")

        result = x.value

        #standardscaler normalization
        mean = np.mean(result)
        std = np.std(result) + 1e-8
        result = (result - mean) / std


        return result
