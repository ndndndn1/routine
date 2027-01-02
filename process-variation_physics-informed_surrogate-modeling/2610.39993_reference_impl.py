"""
Reference implementation: Physics-informed uncertainty-aware surrogate
for p-n junction diodes (inspired by arXiv 2610.39993).

Demonstrates:
  1. Physics-informed surrogate for drift-diffusion quantities
  2. Uncertainty estimation via ensemble variance
  3. Process variation propagation through the surrogate

Dependencies: numpy, scipy
"""
import numpy as np
from scipy.spatial.distance import cdist

# --- Simplified drift-diffusion physics ---
def drift_diffusion_1d(doping, length, bias, n_points=50):
    """Simplified 1D p-n junction: returns potential, n_density, p_density.
    doping: doping concentration (normalized)
    length: device length (normalized)
    bias: applied voltage
    """
    x = np.linspace(0, length, n_points)
    x_mid = length / 2.0

    # Built-in potential
    V_bi = 0.7 * np.log(doping**2 + 1)

    # Depletion approximation
    W = np.sqrt(2 * (V_bi - bias) / (doping + 0.1)) * 0.3
    W = np.clip(W, 0.01, length * 0.4)

    # Potential profile
    potential = np.where(
        x < x_mid - W/2,
        -V_bi / 2,
        np.where(
            x > x_mid + W/2,
            V_bi / 2 + bias,
            -V_bi / 2 + (V_bi + bias) * (x - (x_mid - W/2)) / (W + 1e-10)
        )
    )

    # Carrier densities (simplified Boltzmann)
    n_density = doping * np.exp(-potential / 0.026)
    p_density = doping * np.exp(potential / 0.026)

    # Derived quantities
    current = doping * (np.exp(bias / 0.026) - 1) * 1e-3
    peak_field = (V_bi + bias) / (W + 1e-10)

    return {
        'potential': potential.mean(),
        'n_density': np.log10(n_density.mean() + 1e-15),
        'p_density': np.log10(p_density.mean() + 1e-15),
        'current': current,
        'depletion_width': W,
        'peak_field': peak_field,
    }


# --- Physics-informed GP surrogate ---
class PIGPSurrogate:
    """GP surrogate with physics-informed mean function."""
    def __init__(self, ls=0.3, noise=1e-4, n_ensemble=5):
        self.ls = ls
        self.noise = noise
        self.n_ensemble = n_ensemble
        self.models = []

    def _kernel(self, X1, X2):
        return np.exp(-0.5 * cdist(X1, X2, 'sqeuclidean') / self.ls**2)

    def _physics_mean(self, X):
        """Physics-based mean function from drift-diffusion."""
        results = []
        for x in X:
            dd = drift_diffusion_1d(x[0], x[1], x[2])
            results.append([dd['current'], dd['depletion_width'],
                           dd['peak_field']])
        return np.array(results)

    def fit(self, X, Y):
        """Fit ensemble of GPs with physics-informed mean."""
        self.X_train = X.copy()
        self.Y_train = Y.copy()
        self.physics_mean_train = self._physics_mean(X)
        self.residuals = Y - self.physics_mean_train

        self.models = []
        for i in range(self.n_ensemble):
            idx = np.random.choice(len(X), len(X), replace=True)
            K = self._kernel(X[idx], X[idx]) + self.noise * np.eye(len(idx))
            K_inv = np.linalg.inv(K)
            self.models.append((X[idx], self.residuals[idx], K_inv))

    def predict(self, X_test):
        """Predict with uncertainty from ensemble."""
        physics_mean = self._physics_mean(X_test)
        preds = []

        for X_tr, res_tr, K_inv in self.models:
            k_star = self._kernel(X_test, X_tr)
            residual_pred = k_star @ K_inv @ res_tr
            preds.append(physics_mean + residual_pred)

        preds = np.array(preds)
        mean = preds.mean(axis=0)
        std = preds.std(axis=0)
        return mean, std


def process_variation_analysis(surrogate, nominal, variations, n_mc=200):
    """Monte Carlo propagation of process variations through surrogate."""
    rng = np.random.RandomState(42)
    samples = nominal + variations * rng.randn(n_mc, len(nominal))
    samples = np.clip(samples, 0.1, 5.0)

    means, stds = surrogate.predict(samples)

    output_mean = means.mean(axis=0)
    output_std = means.std(axis=0)
    epistemic_mean = stds.mean(axis=0)

    return {
        'output_mean': output_mean,
        'output_std_aleatoric': output_std,
        'epistemic_uncertainty': epistemic_mean,
    }


if __name__ == "__main__":
    np.random.seed(42)
    print("=== Physics-Informed UA Surrogate for p-n Junction ===\n")

    # Generate training data
    N = 200
    X_train = np.column_stack([
        np.random.uniform(0.5, 3.0, N),   # doping
        np.random.uniform(0.5, 2.0, N),   # length
        np.random.uniform(-0.5, 0.8, N),  # bias
    ])
    Y_train = np.array([
        [drift_diffusion_1d(x[0], x[1], x[2])['current'],
         drift_diffusion_1d(x[0], x[1], x[2])['depletion_width'],
         drift_diffusion_1d(x[0], x[1], x[2])['peak_field']]
        for x in X_train
    ])

    # Train surrogate
    surr = PIGPSurrogate(ls=0.4, noise=1e-3, n_ensemble=5)
    surr.fit(X_train, Y_train)

    # Test prediction
    X_test = np.array([[1.5, 1.0, 0.3]])
    mean, std = surr.predict(X_test)
    print(f"Test input: doping=1.5, length=1.0, bias=0.3V")
    print(f"Predicted [current, W_dep, E_peak]: {mean[0]}")
    print(f"Uncertainty (std):                   {std[0]}")

    # Process variation analysis
    nominal = np.array([1.5, 1.0, 0.3])
    variations = np.array([0.15, 0.05, 0.02])  # 10%, 5%, ~7% variation
    pv = process_variation_analysis(surr, nominal, variations)
    print(f"\n--- Process Variation Analysis ---")
    print(f"Nominal: doping=1.5±0.15, length=1.0±0.05, bias=0.3±0.02")
    print(f"Output mean: {pv['output_mean']}")
    print(f"Output std (process variation): {pv['output_std_aleatoric']}")
    print(f"Epistemic uncertainty (model):  {pv['epistemic_uncertainty']}")
