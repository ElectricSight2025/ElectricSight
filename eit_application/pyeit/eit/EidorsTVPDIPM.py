from pyeit.eit.base import EitBase
import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve, cg

class EidorsTVPDIPM(EitBase):
    def __init__(self, mesh, protocol):
        super().__init__(mesh, protocol)
        self.is_ready = False

    def setup(self, beta=1e-3, alpha1=0.01, alpha2=2, maxiter=10, min_change=1e-5):
        self.J, self.v0 = self.fwd.compute_jac()
        self.el2no = self.mesh.element
        self.beta = beta
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.maxiter = maxiter
        self.min_change = min_change
        self.G = self._build_tv_operator(self.el2no)
        self.is_ready = True

    def _compute_h(self, J=None, p=None, lamb=None, method=None):
        return None

    def _build_tv_operator(self, el2no):
        ne = el2no.shape[0]
        G_list = []
        for i in range(ne):
            for j in range(i+1, ne):
                shared_nodes = np.intersect1d(el2no[i], el2no[j])
                if len(shared_nodes) >= 2:
                    row = np.zeros(ne)
                    row[i] = 1
                    row[j] = -1
                    G_list.append(row)
        G = np.vstack(G_list)
        norm = np.linalg.norm(G, axis=1) + 1e-8
        return diags(1 / norm) @ G

    def solve(self, v1, v0, normalize=True, log_scale=False):
        ds = (v1 - v0)
        J = self.J
        G = self.G

        n_elem = J.shape[1]
        n_grad = G.shape[0]

        beta = self.beta
        decay_beta = 0.7
        alpha1 = self.alpha1
        alpha2 = self.alpha2

        # ----------- EIDORS 风格 Tikhonov 初始化 ----------
        A = J.T @ J + alpha1 * eye(n_elem)
        b = J.T @ ds
        x, _ = cg(A, b, maxiter=1000)

        dual = np.zeros(n_grad)
        Obj_old = np.inf

        print(f"J max: {np.max(J):.4e}")
        print(f"J min: {np.min(J):.4e}")
        print(f"J mean: {np.mean(J):.4e}")

        for iter in range(self.maxiter):
            v_sim = J @ x
            z = G @ x
            eta = np.sqrt(z**2 + beta)

            grad = J.T @ (v_sim - ds) + alpha2 * G.T @ (z / eta)

            primal = np.sum(np.abs(z))
            dual_obj = np.sum(dual * z)
            Obj = np.linalg.norm(v_sim - ds)**2 + alpha2 * primal

            rel_change = np.abs(Obj - Obj_old) / (Obj_old + 1e-8)

            print(f"Iter {iter+1}: Obj={Obj:.4e}, RelChange={rel_change:.4e}, Primal={primal:.4e}, Dual={dual_obj:.4e}")

            if rel_change < self.min_change:
                break

            Obj_old = Obj

            # Hessian
            E_inv = diags(1.0 / eta)
            F = diags(1 - (dual * z) / eta**2)
            H = J.T @ J + alpha2 * G.T @ (E_inv @ F @ G)

            rhs = -grad
            dx = spsolve(H, rhs)

            # Line search
            step_sizes = [0, 1e-4, 1e-3, 1e-2, 0.1, 0.2, 0.5, 0.8, 1.0]
            costs = []
            for step in step_sizes:
                x_temp = x + step * dx
                z_temp = G @ x_temp
                v_temp = J @ x_temp
                cost = 0.5 * np.linalg.norm(v_temp - ds)**2 + alpha2 * np.sum(np.abs(z_temp))
                costs.append(cost)

            best_idx = np.argmin(costs)
            step_len = step_sizes[best_idx]

            x += step_len * dx

            # Dual 更新
            z = G @ x
            eta = np.sqrt(z**2 + beta)

            de_dual = -dual + z / eta + F @ (G @ dx) / eta
            de_dual[de_dual == 0] = 1e-6
            lims = np.sign(de_dual)
            clearance = lims - dual
            steps_dual = clearance / de_dual
            steps_dual[steps_dual == 0] = 1.0
            step_dual = min(1.0, 0.99 * np.min(steps_dual))

            dual += step_dual * de_dual

            # 可选边界控制
            x = np.clip(x, -10, 10)

            # beta 衰减
            beta *= decay_beta
            decay_beta *= 0.8
            beta = max(beta, 1e-12)

        if normalize:
            mean = np.mean(x)
            std = np.std(x) + 1e-8
            x_norm = (x - mean) / std
            return x_norm
        else:
            return x
