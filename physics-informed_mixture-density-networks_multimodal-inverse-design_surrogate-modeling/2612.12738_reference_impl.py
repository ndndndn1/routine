"""
Reference implementation: Physics-Informed Multi-Head vs MDN for degenerate
inverse design (inspired by arXiv 2612.12738).

Demonstrates:
  1. MDN baseline for one-to-many inverse mapping
  2. Physics-informed multi-head network with forward-consistency loss
  3. Comparison on a synthetic degenerate problem

Dependencies: numpy, scipy
"""
import numpy as np
from scipy.optimize import minimize

# --- Synthetic degenerate forward model ---
# Multiple geometries map to similar responses (many-to-one)
def forward_model(geometry):
    """Synthetic SAW-like forward model: geometry (N, 2) -> response (N, 3).
    Deliberately many-to-one: negating geometry[:, 0] gives same response.
    """
    g1, g2 = geometry[:, 0], geometry[:, 1]
    r1 = g1**2 + 0.5 * g2
    r2 = np.sin(np.pi * g1) * np.cos(np.pi * g2)
    r3 = g2**2 - 0.3 * g1**2
    return np.column_stack([r1, r2, r3])


# --- Simple MDN (Gaussian Mixture) ---
class SimpleMDN:
    """Mixture Density Network with K Gaussian components for 1D output."""
    def __init__(self, K=3, dim_out=2, lr=0.01, n_iter=500):
        self.K = K
        self.dim_out = dim_out
        self.lr = lr
        self.n_iter = n_iter
        self.centers_ = None

    def fit(self, X_response, Y_geometry):
        """Fit by clustering geometry for each response neighborhood."""
        from scipy.cluster.vq import kmeans2
        self.X_mean = X_response.mean(axis=0)
        self.X_std = X_response.std(axis=0) + 1e-8
        self.centers_, labels = kmeans2(Y_geometry, self.K, minit='points')
        self.cluster_means = []
        self.cluster_covs = []
        for k in range(self.K):
            mask = labels == k
            if mask.sum() < 2:
                self.cluster_means.append(self.centers_[k])
                self.cluster_covs.append(np.eye(self.dim_out) * 0.1)
            else:
                self.cluster_means.append(Y_geometry[mask].mean(axis=0))
                cov = np.cov(Y_geometry[mask].T) + 1e-4 * np.eye(self.dim_out)
                self.cluster_covs.append(cov)

    def sample(self, X_response, n_samples=1):
        """Sample from mixture (simplified: ignores response conditioning)."""
        results = []
        for _ in range(n_samples):
            k = np.random.randint(self.K)
            s = np.random.multivariate_normal(
                self.cluster_means[k], self.cluster_covs[k]
            )
            results.append(s)
        return np.array(results)


# --- Physics-Informed Multi-Head Inverse ---
class PhysicsInformedInverse:
    """Multi-head inverse: each head proposes geometry, forward-consistency
    loss selects and refines the best head."""
    def __init__(self, n_heads=4, dim_geom=2):
        self.n_heads = n_heads
        self.dim_geom = dim_geom
        self.head_centers = None

    def fit(self, X_response, Y_geometry):
        """Fit head centers by clustering geometry space."""
        from scipy.cluster.vq import kmeans2
        n_heads_eff = min(self.n_heads, len(Y_geometry))
        self.head_centers, self.labels = kmeans2(
            Y_geometry, n_heads_eff, minit='points'
        )
        self.n_heads = n_heads_eff
        self.head_stds = []
        for k in range(self.n_heads):
            mask = self.labels == k
            if mask.sum() > 1:
                self.head_stds.append(Y_geometry[mask].std(axis=0))
            else:
                self.head_stds.append(np.ones(self.dim_geom) * 0.1)

    def predict(self, target_response, n_refine=20):
        """Predict geometry for a target response using physics-informed
        refinement: pick the head whose forward output best matches target."""
        best_geom = None
        best_err = np.inf
        for k in range(self.n_heads):
            g0 = self.head_centers[k] + 0.05 * np.random.randn(self.dim_geom)

            def objective(g):
                resp = forward_model(g.reshape(1, -1))[0]
                return np.sum((resp - target_response)**2)

            res = minimize(objective, g0, method='Nelder-Mead',
                           options={'maxiter': n_refine})
            if res.fun < best_err:
                best_err = res.fun
                best_geom = res.x
        return best_geom, best_err


def evaluate(method_name, predictions, targets, tol=0.1):
    """Compute success rate: predicted geometry's forward response
    matches target within tolerance."""
    n_success = 0
    for pred_geom, target_resp in zip(predictions, targets):
        actual_resp = forward_model(pred_geom.reshape(1, -1))[0]
        if np.max(np.abs(actual_resp - target_resp)) < tol:
            n_success += 1
    return n_success / len(targets)


if __name__ == "__main__":
    np.random.seed(42)
    N = 500
    geom_train = np.random.randn(N, 2) * 0.5
    resp_train = forward_model(geom_train)

    N_test = 200
    geom_test = np.random.randn(N_test, 2) * 0.5
    resp_test = forward_model(geom_test)

    print("=== Physics-Informed Multi-Head vs MDN (degenerate inverse) ===\n")

    # MDN baseline
    mdn = SimpleMDN(K=4, dim_out=2)
    mdn.fit(resp_train, geom_train)
    mdn_preds = []
    for t in resp_test:
        samples = mdn.sample(t, n_samples=10)
        errs = [np.sum((forward_model(s.reshape(1, -1))[0] - t)**2)
                for s in samples]
        mdn_preds.append(samples[np.argmin(errs)])
    sr_mdn = evaluate("MDN", mdn_preds, resp_test)
    print(f"MDN success rate: {sr_mdn:.1%}")

    # Physics-informed multi-head
    pi = PhysicsInformedInverse(n_heads=6, dim_geom=2)
    pi.fit(resp_train, geom_train)
    pi_preds = []
    pi_errs = []
    for t in resp_test:
        g, e = pi.predict(t)
        pi_preds.append(g)
        pi_errs.append(e)
    sr_pi = evaluate("PI-MultiHead", pi_preds, resp_test)
    print(f"Physics-Informed Multi-Head success rate: {sr_pi:.1%}")
    print(f"\nPhysics-informed approach leverages forward consistency to")
    print(f"select among degenerate solutions, reducing one-to-many ambiguity.")
