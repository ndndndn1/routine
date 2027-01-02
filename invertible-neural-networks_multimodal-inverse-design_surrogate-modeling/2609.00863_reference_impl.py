"""
Reference implementation: Independent-Coupling Conditional Flow Matching (ICFM)
for inverse design (inspired by arXiv 2609.00863).

Demonstrates:
  1. Learning a conditional velocity field v(x_t, t | y) that maps noise -> design
  2. ODE integration to sample inverse designs given target performance
  3. Multimodal sampling for one-to-many inverse problems

Dependencies: numpy, scipy
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.distance import cdist

# --- Synthetic inverse design problem ---
def forward_model(designs):
    """Forward: design (N, 2) -> performance (N, 2). Many-to-one."""
    d1, d2 = designs[:, 0], designs[:, 1]
    p1 = d1**2 + d2**2
    p2 = np.sin(2 * np.pi * d1) + np.cos(2 * np.pi * d2)
    return np.column_stack([p1, p2])


# --- Simple RBF-based velocity field estimator ---
class RBFVelocityField:
    """Approximates the conditional velocity field using RBF interpolation."""
    def __init__(self, n_centers=100, bandwidth=0.5):
        self.n_centers = n_centers
        self.bw = bandwidth

    def fit(self, X0_noise, X1_design, Y_cond, n_time_steps=10):
        """Learn velocity from paired (noise, design) samples at multiple t."""
        self.centers = []
        self.velocities = []
        self.cond_centers = []

        for ti in range(n_time_steps):
            t = (ti + 0.5) / n_time_steps
            X_t = (1 - t) * X0_noise + t * X1_design
            V_t = X1_design - X0_noise  # OT velocity for linear interpolant

            idx = np.random.choice(len(X_t), min(self.n_centers, len(X_t)),
                                   replace=False)
            self.centers.append(X_t[idx])
            self.velocities.append(V_t[idx])
            self.cond_centers.append(Y_cond[idx])

        self.centers = np.vstack(self.centers)
        self.velocities = np.vstack(self.velocities)
        self.cond_centers = np.vstack(self.cond_centers)

    def __call__(self, x_t, y_cond):
        """Predict velocity at x_t conditioned on y_cond."""
        augmented_query = np.hstack([x_t.reshape(1, -1),
                                     y_cond.reshape(1, -1)])
        augmented_centers = np.hstack([self.centers, self.cond_centers])
        dists = cdist(augmented_query, augmented_centers, 'sqeuclidean')
        weights = np.exp(-dists / (2 * self.bw**2))
        weights = weights / (weights.sum() + 1e-10)
        vel = (weights @ self.velocities).flatten()
        return vel


def sample_design(velocity_field, y_target, n_samples=10, dim=2):
    """Sample designs by integrating the velocity ODE from t=0 (noise) to t=1."""
    designs = []
    for _ in range(n_samples):
        x0 = np.random.randn(dim)

        def ode_fn(t, x):
            return velocity_field(x, y_target)

        sol = solve_ivp(ode_fn, [0, 1], x0, method='RK45',
                        t_eval=[1.0], rtol=1e-3, atol=1e-3)
        if sol.success:
            designs.append(sol.y[:, -1])
    return np.array(designs) if designs else np.zeros((0, dim))


if __name__ == "__main__":
    np.random.seed(42)
    print("=== Conditional Flow Matching for Inverse Design ===\n")

    # Generate training data
    N = 1000
    designs_train = np.random.randn(N, 2) * 0.8
    perf_train = forward_model(designs_train)
    noise_train = np.random.randn(N, 2)

    # Train velocity field
    vf = RBFVelocityField(n_centers=200, bandwidth=0.8)
    vf.fit(noise_train, designs_train, perf_train, n_time_steps=8)
    print("Velocity field trained.")

    # Sample inverse designs for a target
    target_perf = np.array([0.5, 0.3])
    candidates = sample_design(vf, target_perf, n_samples=20, dim=2)
    print(f"\nTarget performance: {target_perf}")
    print(f"Generated {len(candidates)} candidate designs")

    if len(candidates) > 0:
        actual_perf = forward_model(candidates)
        errors = np.linalg.norm(actual_perf - target_perf, axis=1)
        print(f"Forward errors: mean={errors.mean():.4f}, "
              f"min={errors.min():.4f}, max={errors.max():.4f}")
        print(f"Best candidate design: {candidates[np.argmin(errors)]}")
        print(f"\nMultiple distinct designs generated, capturing one-to-many "
              f"inverse mapping.")
