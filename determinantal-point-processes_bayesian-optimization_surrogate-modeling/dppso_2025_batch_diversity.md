# Enhancing Batch Diversity in Surrogate Optimization: A Determinantal Point Processes Approach

- **DOI**: [10.1145/3721296](https://doi.org/10.1145/3721296)
- **저자**: Nazanin Nezami, Hadi Anahideh
- **게재**: ACM Transactions on Evolutionary Learning and Optimization (2025)
- **출판일**: 2025-08-29
- **매칭 키워드**: Determinantal Point Processes, bayesian optimization, surrogate modeling

## Methods

비용이 큰 블랙박스 함수의 배치 서로게이트 최적화에 DPP(Determinantal Point Processes)를 적용하여 배치 다양성을 보장하는 DPPSO 프레임워크:

1. **Scored DPP 커널**: 서로게이트 모델(GP) 예측값으로 품질(quality) 점수를, 설계 공간에서의 거리로 다양성(diversity) 점수를 구성. L-앙상블 커널: L_ij = q_i · S_ij · q_j, 여기서 q_i는 품질 점수, S_ij는 유사도 행렬
2. **DPP 기반 배치 선택**: 각 반복에서 서로게이트를 적합한 뒤, 후보 집합에서 DPP 샘플링으로 배치를 선택. DPP의 반발(repulsion) 특성이 자연스러운 탐색-활용 균형 제공
3. **이론적 보장**: 거의 최적 점을 샘플링할 확률에 대한 이론적 하한 도출

기존 배치 BO(q-EI, TURBO, KB 등)와의 비교에서 고차원 블랙박스 최적화 문제를 대상으로 평가.

## Conclusion

DPP 기반 배치 선택이 기존 배치 BO 방법 대비 배치 내 다양성을 체계적으로 보장하면서도 수렴 속도를 유지하거나 개선. 특히 고차원 설계 공간에서 DPP의 반발 특성이 모드 붕괴(mode collapse)를 방지하여, 다대일 순방향 문제의 역설계에서 다수의 유효 해 영역을 균형있게 탐색하는 데 효과적.

서로게이트 기반 최적화에서 배치 다양성의 중요성을 이론적, 실증적으로 입증. 역설계에서 해의 다중성에 의한 탐색 공간 폭발을 DPP의 행렬식 기반 반발력으로 제어하는 원리적 접근법을 제시.

## Code

공식 DPPSO 코드 미공개. 아래는 DPP 기반 배치 서로게이트 최적화의 최소 재현:

```python
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from scipy.linalg import det, cho_factor, cho_solve

class DPPSO:
    """DPP 기반 배치 서로게이트 최적화"""
    def __init__(self, objective, dim, bounds, batch_size=5):
        self.objective = objective
        self.dim = dim
        self.bounds = np.array(bounds)
        self.batch_size = batch_size
        self.X = []
        self.y = []
        self.gp = GaussianProcessRegressor(kernel=Matern(nu=2.5), normalize_y=True)

    def _quality_scores(self, X_cand):
        """서로게이트 예측 기반 품질 점수"""
        mu, sigma = self.gp.predict(X_cand, return_std=True)
        # Expected Improvement를 품질 점수로 사용
        best_y = np.min(self.y)
        from scipy.stats import norm
        imp = best_y - mu
        Z = imp / (sigma + 1e-8)
        ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
        return ei + 1e-10  # 양수 보장

    def _similarity_matrix(self, X_cand, lengthscale=1.0):
        """RBF 유사도 행렬"""
        from scipy.spatial.distance import cdist
        D = cdist(X_cand, X_cand, 'sqeuclidean')
        return np.exp(-D / (2 * lengthscale ** 2))

    def _dpp_sample(self, L, k):
        """L-앙상블에서 k개 아이템 DPP 샘플링 (greedy 근사)"""
        n = L.shape[0]
        selected = []
        remaining = list(range(n))
        for _ in range(k):
            if not remaining:
                break
            if not selected:
                probs = np.diag(L)[remaining]
            else:
                probs = []
                for idx in remaining:
                    subset = selected + [idx]
                    L_sub = L[np.ix_(subset, subset)]
                    probs.append(max(det(L_sub), 1e-30))
                probs = np.array(probs)
            probs = probs / (probs.sum() + 1e-30)
            chosen_local = np.random.choice(len(remaining), p=probs)
            selected.append(remaining.pop(chosen_local))
        return selected

    def optimize(self, n_init=10, n_iterations=20, n_candidates=1000):
        # 초기화
        X_init = np.random.uniform(self.bounds[:, 0], self.bounds[:, 1], (n_init, self.dim))
        y_init = np.array([self.objective(x) for x in X_init])
        self.X = list(X_init)
        self.y = list(y_init)

        for it in range(n_iterations):
            self.gp.fit(np.array(self.X), np.array(self.y))
            X_cand = np.random.uniform(self.bounds[:, 0], self.bounds[:, 1],
                                       (n_candidates, self.dim))
            q = self._quality_scores(X_cand)
            S = self._similarity_matrix(X_cand)
            L = np.outer(q, q) * S

            batch_idx = self._dpp_sample(L, self.batch_size)
            X_batch = X_cand[batch_idx]
            y_batch = np.array([self.objective(x) for x in X_batch])

            self.X.extend(list(X_batch))
            self.y.extend(list(y_batch))

        best_idx = np.argmin(self.y)
        return np.array(self.X)[best_idx], self.y[best_idx]
```
