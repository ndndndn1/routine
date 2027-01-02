"""
Reference implementation: ORO (Online Refinement, Offline Reuse) for
coupled inverse-forward design learning (inspired by arXiv 2611.40053).

Demonstrates:
  1. Tandem inverse-forward architecture
  2. Online surrogate refinement during search
  3. Offline data reuse for surrogate improvement

Dependencies: numpy, scipy
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import minimize

# --- True expensive simulator ---
def true_simulator(design):
    """Expensive forward model: design (d,) -> response (r,)."""
    d = design
    r1 = np.sin(np.pi * d[0]) * np.exp(-d[1]**2)
    r2 = d[0]**2 + 0.5 * d[1] - d[0] * d[1]
    return np.array([r1, r2])


# --- RBF-based forward surrogate ---
class RBFSurrogate:
    def __init__(self, bandwidth=0.3, reg=1e-4):
        self.bw = bandwidth
        self.reg = reg
        self.X = None
        self.Y = None

    def fit(self, X, Y):
        self.X = X.copy()
        self.Y = Y.copy()
        K = np.exp(-cdist(X, X, 'sqeuclidean') / (2 * self.bw**2))
        K += self.reg * np.eye(len(X))
        self.W = np.linalg.solve(K, Y)

    def predict(self, X_new):
        K = np.exp(-cdist(X_new, self.X, 'sqeuclidean') / (2 * self.bw**2))
        return K @ self.W

    def add_point(self, x, y):
        if self.X is None:
            self.X = x.reshape(1, -1)
            self.Y = y.reshape(1, -1)
        else:
            self.X = np.vstack([self.X, x])
            self.Y = np.vstack([self.Y, y])
        self.fit(self.X, self.Y)


# --- Inverse network (nearest-neighbor based) ---
class InverseNetwork:
    def __init__(self, dim_design=2):
        self.dim_design = dim_design
        self.response_data = None
        self.design_data = None

    def fit(self, responses, designs):
        self.response_data = responses.copy()
        self.design_data = designs.copy()

    def propose(self, target_response):
        if self.response_data is None or len(self.response_data) < 2:
            return np.random.randn(self.dim_design) * 0.5
        dists = cdist(target_response.reshape(1, -1), self.response_data,
                       'euclidean').flatten()
        k = min(5, len(dists))
        nn_idx = np.argsort(dists)[:k]
        weights = np.exp(-dists[nn_idx])
        weights /= weights.sum()
        proposal = weights @ self.design_data[nn_idx]
        return proposal


# --- ORO: Online Refinement, Offline Reuse ---
def oro_search(target_response, surrogate, inverse_net, n_budget=30,
               dim_design=2):
    """Search for design matching target, refining surrogate online."""
    best_design = None
    best_error = np.inf
    call_count = 0

    for step in range(n_budget):
        # Inverse network proposes candidate
        candidate = inverse_net.propose(target_response)
        candidate += 0.02 * np.random.randn(dim_design)  # exploration noise

        # Evaluate with true simulator
        true_response = true_simulator(candidate)
        call_count += 1

        # Online refinement: update surrogate
        surrogate.add_point(candidate, true_response)

        # Update inverse network with new data
        inverse_net.fit(surrogate.Y, surrogate.X)

        # Track best
        error = np.linalg.norm(true_response - target_response)
        if error < best_error:
            best_error = error
            best_design = candidate.copy()

    return best_design, best_error, call_count


# --- Baseline: standard BO-like approach (no online surrogate update) ---
def bo_baseline(target_response, n_budget=30, dim_design=2):
    """Simple random-search + local refinement baseline."""
    best_design = None
    best_error = np.inf

    for _ in range(n_budget):
        candidate = np.random.randn(dim_design) * 0.8
        true_response = true_simulator(candidate)
        error = np.linalg.norm(true_response - target_response)
        if error < best_error:
            best_error = error
            best_design = candidate.copy()

    # Local refinement around best
    def obj(d):
        return np.linalg.norm(true_simulator(d) - target_response)
    res = minimize(obj, best_design, method='Nelder-Mead',
                   options={'maxiter': 20})
    return res.x, res.fun


if __name__ == "__main__":
    np.random.seed(42)
    print("=== ORO: Online Refinement, Offline Reuse ===\n")

    # Seed the surrogate with a few initial points
    n_init = 5
    X_init = np.random.randn(n_init, 2) * 0.5
    Y_init = np.array([true_simulator(x) for x in X_init])

    target = np.array([0.5, 0.3])
    print(f"Target response: {target}\n")

    # ORO
    surr = RBFSurrogate(bandwidth=0.4)
    surr.fit(X_init, Y_init)
    inv = InverseNetwork(dim_design=2)
    inv.fit(Y_init, X_init)
    oro_design, oro_err, oro_calls = oro_search(target, surr, inv, n_budget=25)
    print(f"ORO: error={oro_err:.4f}, calls={oro_calls + n_init}")

    # Baseline
    bo_design, bo_err = bo_baseline(target, n_budget=30)
    print(f"Baseline: error={bo_err:.4f}, calls=30+local")

    print(f"\nORO final surrogate has {len(surr.X)} points (reusable offline).")
    print("Each simulator call improves the surrogate for future tasks.")
