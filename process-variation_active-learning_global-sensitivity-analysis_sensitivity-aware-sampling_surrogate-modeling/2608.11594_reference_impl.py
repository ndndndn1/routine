"""
Reference implementation: Bayesian Active Learning + GPR Surrogate + Sobol GSA
for process-fracture mapping (inspired by arXiv 2608.11594).

Demonstrates:
  1. GP surrogate for process-property mapping
  2. Active learning loop with uncertainty-based acquisition
  3. Variance-based global sensitivity analysis (Sobol indices)

Dependencies: numpy, scipy
"""
import numpy as np
from scipy.spatial.distance import cdist

# --- Synthetic ground truth: 4-parameter process-fracture function ---
def true_fracture_toughness(X):
    """Synthetic fracture toughness with strong interaction effects.
    X: (N, 4) in [0, 1]^4 — layer_angle, uv_time, layer_height, temperature
    """
    x1, x2, x3, x4 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    main = 2.0 * np.sin(np.pi * x1) + 1.5 * x2**2 - 0.8 * x3
    interaction = 3.0 * x1 * x2 - 2.0 * x2 * x3 + 1.5 * x3 * x4
    noise = 0.05 * np.random.randn(len(X))
    return main + interaction + 0.5 * x4 + noise


# --- GP Surrogate ---
class GPSurrogate:
    def __init__(self, length_scale=0.3, noise_var=1e-4):
        self.ls = length_scale
        self.noise_var = noise_var
        self.X_train = None
        self.y_train = None
        self.K_inv = None

    def _kernel(self, X1, X2):
        sq_dist = cdist(X1, X2, 'sqeuclidean')
        return np.exp(-0.5 * sq_dist / self.ls**2)

    def fit(self, X, y):
        self.X_train = X.copy()
        self.y_train = y.copy()
        K = self._kernel(X, X) + self.noise_var * np.eye(len(X))
        self.K_inv = np.linalg.inv(K)

    def predict(self, X_test):
        k_star = self._kernel(X_test, self.X_train)
        mu = k_star @ self.K_inv @ self.y_train
        var = 1.0 - np.diag(k_star @ self.K_inv @ k_star.T)
        var = np.maximum(var, 1e-10)
        return mu, var


# --- Active Learning Loop ---
def active_learning_loop(n_init=2, n_iter=26, n_candidates=500, dim=4, seed=42):
    rng = np.random.RandomState(seed)

    X_pool = rng.rand(n_candidates, dim)
    y_pool = true_fracture_toughness(X_pool)

    idx_init = rng.choice(n_candidates, n_init, replace=False)
    X_train = X_pool[idx_init].copy()
    y_train = y_pool[idx_init].copy()
    mask = np.ones(n_candidates, dtype=bool)
    mask[idx_init] = False

    gp = GPSurrogate(length_scale=0.3, noise_var=0.01)

    for i in range(n_iter):
        gp.fit(X_train, y_train)
        X_cand = X_pool[mask]
        y_cand = y_pool[mask]
        _, var = gp.predict(X_cand)

        best_local = np.argmax(var)
        global_idx = np.where(mask)[0][best_local]

        X_train = np.vstack([X_train, X_pool[global_idx:global_idx+1]])
        y_train = np.append(y_train, y_pool[global_idx])
        mask[global_idx] = False

    gp.fit(X_train, y_train)
    mu_all, _ = gp.predict(X_pool)
    ss_res = np.sum((y_pool - mu_all)**2)
    ss_tot = np.sum((y_pool - np.mean(y_pool))**2)
    r2 = 1.0 - ss_res / ss_tot
    return gp, X_train, y_train, r2


# --- Sobol Sensitivity (first-order, Monte Carlo) ---
def sobol_first_order(gp, n_samples=4000, dim=4, seed=99):
    rng = np.random.RandomState(seed)
    A = rng.rand(n_samples, dim)
    B = rng.rand(n_samples, dim)

    f_A, _ = gp.predict(A)
    f_B, _ = gp.predict(B)
    var_total = np.var(f_A)

    S = np.zeros(dim)
    for j in range(dim):
        AB_j = A.copy()
        AB_j[:, j] = B[:, j]
        f_AB_j, _ = gp.predict(AB_j)
        S[j] = np.mean(f_B * (f_AB_j - f_A)) / (var_total + 1e-12)
    return S


if __name__ == "__main__":
    print("=== Bayesian Active Learning + Sobol GSA for Process-Fracture Mapping ===\n")

    gp, X_tr, y_tr, r2 = active_learning_loop()
    print(f"GP surrogate trained on {len(X_tr)} points, R² = {r2:.4f}")

    S1 = sobol_first_order(gp)
    param_names = ["layer_angle", "uv_time", "layer_height", "temperature"]
    print("\nFirst-order Sobol indices:")
    for name, s in zip(param_names, S1):
        print(f"  {name:>14s}: {s:.4f}")
    print(f"  {'sum':>14s}: {np.sum(S1):.4f}  (< 1 indicates interaction effects)")
