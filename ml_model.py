# ml_model.py
import joblib
import numpy as np

class MLModel:
    def __init__(self, model_path="models/xgb_model.joblib", feature_path="models/feature_names.csv"):
        self.model = None
        self.features = None

        try:
            self.model = joblib.load(model_path)
            print(f"[MLModel] Loaded model: {model_path}")
        except Exception as e:
            print("[MLModel] ERROR loading model:", e)

        try:
            import pandas as pd
            self.features = pd.read_csv(feature_path, header=None)[0].tolist()
            print(f"[MLModel] Loaded feature list: {self.features}")
        except Exception as e:
            print("[MLModel] ERROR loading feature names:", e)

    def predict_proba(self, X_row_dict):
        """
        X_row_dict = {"ret1":..., "sma10":..., ...}
        Returns probability of next-period up-move.
        """

        if self.model is None or self.features is None:
            print("[MLModel] Model not loaded.")
            return None

        try:
            row = np.array([X_row_dict.get(f, 0) for f in self.features]).reshape(1, -1)
            prob = self.model.predict_proba(row)[0][1]   # probability of UP
            return float(prob)

        except Exception as e:
            print("[MLModel] Prediction error:", e)
            return None
