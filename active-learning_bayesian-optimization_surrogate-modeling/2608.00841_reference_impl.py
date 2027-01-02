"""
Reference implementation: SALE — Sampling-Based Adaptive Active Learning
for surrogate-based Bayesian inference (inspired by arXiv 2608.00841).

Demonstrates:
  1. GP surrogate for log-likelihood approximation
  2. Expected posterior via GP sample paths
  3. Posterior-guided active learning acquisition

Dependencies: numpy, scipy
"""
import numpy as np
from scipy.spatial.distance import cdist

# --- True expensive log-likelihood ---
def true_log_likelihood(theta):
    """Synthetic bimodal log-likelihood: theta in R^1."""
    return -0.5 * ((theta - 1.0)**2) * ((theta + 1.0)**2) + 2.0


# --- GP Surrogate for log-likelihood ---
class GPLogLikSurrogate:
    def __init__(self, length_scale=0.5, noise_var=1e-6):
        self.ls = length_scale
        self.noise_var = noise_var

    def _kernel(self, X1, X2):
        return np.exp(-0.5 * cdist(X1.reshape(-1, 1), X2.reshape(-1, 1),
                                    'sqeuclidean') / self.ls**2)

    def fit(self, X, y):
        self.X = X.copy()
        self.y = y.copy()
        K = self._kernel(X, X) + self.noise_var * np.eye(len(X))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, y))

    def predict(self, X_test):
        k_star = self._kernel(X_test, self.X)
        mu = k_star @ self.alpha
        v = np.linalg.solve(self.L, k_star.T)
        var = 1.0 - np.sum(v**2, axis=0)
        return mu, np.maximum(var, 1e-10)

    def sample_paths(self, X_test, n_samples=50):
        """Draw approximate GP sample paths."""
        mu, var = self.predict(X_test)
        std = np.sqrt(var)
        paths = mu[:, None] + std[:, None] * np.random.randn(len(X_test),
                                                               n_samples)
        return paths


# --- Expected posterior from GP sample paths ---
def expected_posterior(gp, theta_grid, prior, n_samples=100):
    """Compute expected posterior by averaging normalized sample-path posteriors."""
    paths = gp.sample_paths(theta_grid, n_samples=n_samples)
    posteriors = np.zeros((len(theta_grid), n_samples))

    for s in range(n_samples):
        log_lik = paths[:, s]
        log_lik -= log_lik.max()
        unnorm = np.exp(log_lik) * prior
        Z = np.trapz(unnorm, theta_grid)
        if Z > 1e-15:
            posteriors[:, s] = unnorm / Z

    return posteriors.mean(axis=1)


# --- Posterior-guided acquisition ---
def posterior_weighted_acquisition(gp, theta_grid, expected_post):
    """Acquire where posterior mass is high AND surrogate uncertainty is high."""
    _, var = gp.predict(theta_grid)
    acq = expected_post * np.sqrt(var)
    return acq


# --- Active learning loop ---
def sale_loop(n_init=3, n_iter=15, n_grid=200):
    theta_grid = np.linspace(-3, 3, n_grid)
    prior = np.ones(n_grid) / (theta_grid[-1] - theta_grid[0])

    # Initial points
    rng = np.random.RandomState(42)
    X_train = rng.uniform(-3, 3, n_init)
    y_train = np.array([true_log_likelihood(x) for x in X_train])

    gp = GPLogLikSurrogate(length_scale=0.5)

    for i in range(n_iter):
        gp.fit(X_train, y_train)
        exp_post = expected_posterior(gp, theta_grid, prior, n_samples=80)
        acq = posterior_weighted_acquisition(gp, theta_grid, exp_post)

        next_idx = np.argmax(acq)
        next_theta = theta_grid[next_idx]
        next_y = true_log_likelihood(next_theta)

        X_train = np.append(X_train, next_theta)
        y_train = np.append(y_train, next_y)

    gp.fit(X_train, y_train)
    final_post = expected_posterior(gp, theta_grid, prior, n_samples=200)

    # True posterior for comparison
    true_ll = np.array([true_log_likelihood(t) for t in theta_grid])
    true_ll -= true_ll.max()
    true_post = np.exp(true_ll) * prior
    true_post /= np.trapz(true_post, theta_grid)

    tv_dist = 0.5 * np.trapz(np.abs(final_post - true_post), theta_grid)
    return X_train, final_post, true_post, theta_grid, tv_dist


if __name__ == "__main__":
    print("=== SALE: Posterior-Guided Active Learning for Bayesian Inference ===\n")

    X_tr, est_post, true_post, grid, tv = sale_loop()
    print(f"Training points: {len(X_tr)}")
    print(f"Total variation distance: {tv:.4f}")

    # Find posterior modes
    est_modes = grid[np.argsort(est_post)[-2:]]
    true_modes = grid[np.argsort(true_post)[-2:]]
    print(f"Estimated posterior modes: {np.sort(est_modes)}")
    print(f"True posterior modes: {np.sort(true_modes)}")
    print(f"\nSALE concentrates evaluations near posterior mass,")
    print(f"achieving accurate inference with {len(X_tr)} total evaluations.")
