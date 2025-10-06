from pyeit.eit.base import EitBase
import numpy as np
import cvxpy as cp
from scipy.sparse import lil_matrix


class TV(EitBase):
    def __init__(self, mesh, protocol):
        super().__init__(mesh, protocol)

    def setup(self, lamb=0.1, p=1.0, method="PDIPM"):
        self.lamb = lamb
        self.alpha = p
        self.method = method.upper()
        self.J, self.v0 = self.fwd.compute_jac()
        self.H = None
        self.is_ready = True

    def _compute_h(self, J=None, p=None, lamb=None, method=None):
        return None

    def gradient_neighbor_matrix(self, el2no, alpha):  #平滑矩阵
        """
        构建邻接梯度矩阵 G
        """
        print("load smooth gradient")
        ne = el2no.shape[0]
        G = lil_matrix((ne, ne))

        for i in range(ne):
            nodes_i = el2no[i]
            neighbor_idx = np.unique(np.hstack([np.where(el2no == node)[0] for node in nodes_i]))
            neighbor_idx = neighbor_idx[neighbor_idx != i]

            for j in neighbor_idx:
                G[i, j] = -1 / len(neighbor_idx)         
            G[i, i] = alpha  #1.0很平滑  0不平滑  0.3 锐利边缘+去伪影   #alpha可以替换为1 恢复本身设定 可以手动自己定义

        return G.tocsr()
    

    def gradient_tv_matrix(self, el2no):  #经典矩阵
        """
        经典 TV 梯度矩阵
        """
        print("load traditional Gradient")
        ne = el2no.shape[0]
        dim = el2no.shape[1]
        G = lil_matrix((ne * dim, ne))

        for i in range(ne):
            for d in range(dim):
                G[i * dim + d, i] = 1
                neighbor_idx = np.unique(np.where(el2no == el2no[i, d])[0])
                for j in neighbor_idx:
                    if j != i:
                        G[i * dim + d, j] = -1 / len(neighbor_idx)

        return G.tocsr()

    

    def _common_setup(self, v1, v0):
        ds = v1 - v0
        J = self.J
        el2no = self.mesh.element
        #G 矩阵选择 -1 使用经典矩阵
        if self.alpha == -1:    
            G = self.gradient_tv_matrix(el2no)
        else:
            G = self.gradient_neighbor_matrix(el2no, alpha=self.alpha)  #alpha语句可删 用于GUI自定义p

        return ds, J, G

    def _normalize(self, x):
        mean = np.mean(x)
        std = np.std(x) + 1e-8
        return (x - mean) / std
    
    def solve(self, v1, v0, normalize=False, log_scale=False):
        if not self.is_ready:
            raise RuntimeError("TV solver must call setup() before solve()")

        if self.method == "PDIPM":
            return self._solve_pdipm(v1, v0)
        elif self.method == "ADMM":
            return self._solve_admm(v1, v0)
        elif self.method == "FISTA":
            return self._solve_fista(v1, v0)  #接入fista
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def _solve_pdipm(self, v1, v0):
        ds, J, G = self._common_setup(v1, v0)

        x = cp.Variable(J.shape[1])

        data_fidelity = cp.sum_squares(J @ x - ds)
        tv_term = cp.norm1(G @ x)
        l2_term = cp.sum_squares(x)

        objective = cp.Minimize(data_fidelity + self.lamb * tv_term + 1e-5 * l2_term)
        prob = cp.Problem(objective)

        prob.solve(solver=cp.SCS, verbose=True, max_iters=1000)

        print(f"[TV PDIPM] Iterations used: {prob.solver_stats.num_iters}")

        return self._normalize(x.value)
    


    def _solve_admm(self, v1, v0):
        ds, J, G = self._common_setup(v1, v0)

        n = J.shape[1]
        m = G.shape[0]

        x = np.zeros((n, 1))
        z = np.zeros((m, 1))
        u = np.zeros((m, 1))


        rho = 1.0
        lamb = self.lamb

        # 预计算 A = JᵗJ + ρGᵗG + εI，防止病态
        JTJ = J.T @ J
        GTG = G.T @ G
        A = JTJ + rho * GTG + 1e-5*np.eye(n)

        # 建议用 Cholesky 或 inv，问题小的话直接 inv
        A_inv = np.linalg.inv(A)

        ds = ds.reshape(-1, 1)  # 保证 ds 也是列向量

    
        for k in range(50):
            # x-update (least squares step)
            q = J.T @ ds + rho * G.T @ (z - u)
            x = A_inv @ q

        # z-update (soft-thresholding)
            Gx_plus_u = G @ x + u
            Gx_plus_u = np.asarray(Gx_plus_u)
            z = np.multiply(np.sign(Gx_plus_u), np.maximum(np.abs(Gx_plus_u) - lamb/rho, 0))


        # u-update (dual variable)
            u = u + G @ x - z

            if k % 10 == 0:
                primal = np.linalg.norm(G @ x - z)
                dual = np.linalg.norm(-rho * G.T @ (z - z))  # 实际上是0
                loss = np.linalg.norm(J @ x - ds) ** 2 + lamb * np.sum(np.abs(G @ x))
                print(f"[ADMM] iter {k}, Loss={loss:.4f}, Primal={primal:.4f}, Dual={dual:.4f}")

        return np.ravel(self._normalize(x))



    
    
    
    
    
    
    
    
    
    #def _solve_admm(self, v1, v0):     #旧版本admm
        ds, J, G = self._common_setup(v1, v0)

        x = cp.Variable(J.shape[1])
        z = cp.Variable(G.shape[0])

        #rho = 1.0  # ADMM penalty

        data_fidelity = cp.sum_squares(J @ x - ds)
        l2_term = cp.sum_squares(x)

        constraints = [G @ x - z == 0]

        objective = cp.Minimize(data_fidelity + self.lamb * cp.norm1(z) + 1e-5 * l2_term)
        prob = cp.Problem(objective, constraints)

        prob.solve(solver=cp.SCS, verbose=True, max_iters=1000)

        print(f"[TV ADMM] Iterations used: {prob.solver_stats.num_iters}")

        return self._normalize(x.value)
    


    def _solve_fista(self, v1, v0):
        ds, J, G = self._common_setup(v1, v0)
        u, s, vh = np.linalg.svd(J, full_matrices=False)
        print("Jacobian SVD σ_max:", s[0], "σ_min:", s[-1])
        print("Condition number:", s[0]/(s[-1] + 1e-12))

        el2no = self.mesh.element
        G = self.gradient_tv_matrix(el2no)

        ds = ds / (np.linalg.norm(ds) + 1e-8)

        n = J.shape[1]
        x = np.zeros(n)
        y = np.zeros(n)
        t = 1

        L = np.linalg.norm(J.T @ J, 2) + 1e-3
        lamb = self.lamb

        for k in range(50):
            grad_data = 2 * J.T @ (J @ y - ds)

            # Gradient step
            x_temp = y - (1 / L) * grad_data

            # Soft-threshold directly on x (L1 shrinkage proxy for TV)
            x_new = np.sign(x_temp) * np.maximum(np.abs(x_temp) - lamb / L, 0)

            # FISTA momentum
            t_new = (1 + np.sqrt(1 + 4 * t ** 2)) / 2
            y = x_new + ((t - 1) / t_new) * (x_new - x)

            x = x_new
            t = t_new
            if k % 10 == 0:
                loss = np.linalg.norm(J @ x - ds) ** 2 + self.lamb * np.sum(np.abs(G @ x))
                print(f"[FISTA] iter {k}, Loss={loss:.4f}")
                print("J norm:", np.linalg.norm(J, 'fro'))
                try:
                    G_norm = np.linalg.norm(G.toarray(), 'fro')
                except AttributeError:
                    G_norm = np.sqrt((G.multiply(G)).sum())
                print("G norm:", G_norm)

        return self._normalize(x)
