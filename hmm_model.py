# hmm_model.py
"""
HMM wrapper using hmmlearn GaussianHMM.
- fit(X) where X is (n_samples, n_features)
- predict_state(feature_row)
- state_probs(feature_row)
- save/load model
"""

import numpy as np
from hmmlearn import hmm
import joblib

class RegimeHMM:
    def __init__(self, n_states=3, cov_type='diag', n_iter=200, random_state=42):
        self.n_states = n_states
        self.model = hmm.GaussianHMM(n_components=n_states, covariance_type=cov_type,
                                     n_iter=n_iter, random_state=random_state)
        self.trained = False

    def fit(self, X):
        """
        X: numpy array shape (n_samples, n_features)
        """
        self.model.fit(X)
        self.trained = True

    def predict_state(self, X_row):
        if not self.trained:
            raise RuntimeError("HMM not trained")
        return int(self.model.predict(X_row.reshape(1,-1))[0])

    def predict_sequence(self, X):
        if not self.trained:
            raise RuntimeError("HMM not trained")
        return self.model.predict(X)

    def state_probs(self, X_row):
        if not self.trained:
            raise RuntimeError("HMM not trained")
        logprob, posteriors = self.model.score_samples(X_row.reshape(1,-1))
        return posteriors.flatten()

    def save(self, path):
        joblib.dump(self.model, path)

    def load(self, path):
        self.model = joblib.load(path)
        self.trained = True

# quick demo
if __name__ == "__main__":
    rng = np.random.RandomState(0)
    X = np.column_stack([rng.randn(1000), rng.randn(1000)*0.5])
    m = RegimeHMM(n_states=3)
    m.fit(X)
    print("state:", m.predict_state(X[-1]))
    print("probs:", m.state_probs(X[-1]))
