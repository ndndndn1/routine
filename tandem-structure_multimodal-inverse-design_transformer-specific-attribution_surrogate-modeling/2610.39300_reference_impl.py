"""
Reference implementation: Autoregressive Transformer for multi-solution
inverse design of binary pixel grids (inspired by arXiv 2610.39300).

Demonstrates:
  1. Autoregressive pixel generation conditioned on target response
  2. Multi-solution sampling via temperature-based decoding
  3. Forward surrogate verification of diverse designs

Dependencies: numpy, scipy
"""
import numpy as np
from scipy.spatial.distance import cdist

# --- Forward surrogate for 4x4 binary pixel grid ---
def pixel_features(grid):
    """Extract features from binary pixel grids (N, 16)."""
    N = grid.shape[0]
    g = grid.reshape(N, 4, 4)
    row_sums = g.sum(axis=2)  # (N, 4)
    col_sums = g.sum(axis=1)  # (N, 4)
    diag1 = np.array([g[:, i, i] for i in range(4)]).T  # (N, 4)
    total = grid.sum(axis=1, keepdims=True)  # (N, 1)
    return np.hstack([row_sums, col_sums, diag1, total])


def forward_surrogate(grid):
    """Surrogate: binary grid (N, 16) -> response (N, 3)."""
    feat = pixel_features(grid)
    r1 = 0.3 * feat[:, 0] - 0.2 * feat[:, 1] + 0.1 * feat[:, 4]
    r2 = np.sin(0.5 * feat[:, 12]) + 0.15 * feat[:, 8]
    r3 = feat[:, 2] * feat[:, 6] * 0.1 - 0.05 * feat[:, 3]
    return np.column_stack([r1, r2, r3])


# --- Autoregressive model (simplified RBF-based) ---
class SimpleARInverse:
    """Simplified autoregressive inverse: generates binary pixels sequentially,
    conditioned on target response and previous pixels."""
    def __init__(self, n_pixels=16, n_response=3):
        self.n_pixels = n_pixels
        self.n_response = n_response
        self.pixel_logits = None

    def fit(self, grids, responses):
        """Learn conditional pixel probabilities."""
        self.train_grids = grids.copy()
        self.train_responses = responses.copy()
        self.resp_mean = responses.mean(axis=0)
        self.resp_std = responses.std(axis=0) + 1e-8

    def _nearest_match_prob(self, partial_grid, pixel_idx, target_resp,
                            k=20, temperature=1.0):
        """Estimate P(pixel_i=1 | partial, target) from nearest training data."""
        resp_norm = (target_resp - self.resp_mean) / self.resp_std
        train_resp_norm = (self.train_responses - self.resp_mean) / self.resp_std

        if pixel_idx > 0:
            partial_dist = cdist(
                partial_grid[:pixel_idx].reshape(1, -1),
                self.train_grids[:, :pixel_idx],
                'hamming'
            ).flatten()
            resp_dist = cdist(
                resp_norm.reshape(1, -1), train_resp_norm, 'euclidean'
            ).flatten()
            combined_dist = partial_dist + 0.5 * resp_dist
        else:
            combined_dist = cdist(
                resp_norm.reshape(1, -1), train_resp_norm, 'euclidean'
            ).flatten()

        nn_idx = np.argsort(combined_dist)[:k]
        p1 = self.train_grids[nn_idx, pixel_idx].mean()
        p1 = np.clip(p1, 0.05, 0.95)

        logit = np.log(p1 / (1 - p1)) / temperature
        p1_tempered = 1.0 / (1.0 + np.exp(-logit))
        return p1_tempered

    def sample(self, target_resp, n_samples=5, temperature=1.0):
        """Autoregressively sample binary grids."""
        results = []
        for _ in range(n_samples):
            grid = np.zeros(self.n_pixels)
            for i in range(self.n_pixels):
                p1 = self._nearest_match_prob(
                    grid, i, target_resp, temperature=temperature
                )
                grid[i] = 1.0 if np.random.rand() < p1 else 0.0
            results.append(grid.copy())
        return np.array(results)


# --- Symmetry canonicalization ---
def canonicalize(grid_4x4):
    """Return canonical form among 8 symmetry equivalents (4 rot + 4 flip)."""
    g = grid_4x4.reshape(4, 4)
    variants = []
    for k in range(4):
        r = np.rot90(g, k)
        variants.append(r.flatten())
        variants.append(np.fliplr(r).flatten())
    return min(variants, key=lambda x: tuple(x))


if __name__ == "__main__":
    np.random.seed(42)
    print("=== AR Transformer for Multi-Solution Inverse Design ===\n")

    # Training data
    N = 2000
    grids = (np.random.rand(N, 16) > 0.5).astype(float)
    responses = forward_surrogate(grids)

    # Canonicalize training data
    canon_grids = np.array([canonicalize(g) for g in grids])

    # Fit AR model
    ar = SimpleARInverse(n_pixels=16, n_response=3)
    ar.fit(canon_grids, responses)

    # Generate multi-solution designs for a target
    target = np.array([0.3, 0.5, 0.02])
    print(f"Target response: {target}")

    samples = ar.sample(target, n_samples=10, temperature=1.2)
    predicted_responses = forward_surrogate(samples)
    errors = np.linalg.norm(predicted_responses - target, axis=1)

    print(f"\nGenerated {len(samples)} diverse designs:")
    for i, (s, e) in enumerate(zip(samples, errors)):
        print(f"  Design {i}: {int(s.sum()):2d} pixels on, error={e:.4f}")

    # Check diversity
    unique = len(set(tuple(s) for s in samples))
    print(f"\nUnique designs: {unique}/{len(samples)}")
    print(f"Best error: {errors.min():.4f}")
    print(f"\nAutoregressive sampling naturally produces diverse solutions,")
    print(f"unlike tandem networks which return a single point estimate.")
