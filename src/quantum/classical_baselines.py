"""
Classical Baselines: SVM (RBF) + XGBoost for Binary Abnormal-Development Prediction
======================================================================================
These operate on the same PCA-reduced Mamba embeddings as the quantum classifiers,
providing a direct head-to-head benchmark.

Usage:
    from src.quantum.classical_baselines import ClassicalSVM, XGBoostClassifier
    svm = ClassicalSVM()
    svm.fit(X_train, y_train)
    metrics = svm.evaluate(X_test, y_test)
"""

import os
import torch
import numpy as np
import logging
import time
from typing import Dict, Any

from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
import joblib

logger = logging.getLogger("ClassicalBaselines")
logging.basicConfig(level=logging.INFO, format="%(name)s | %(levelname)s | %(message)s")


# ── Attempt XGBoost import with graceful fallback ──────────────────────────
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    logger.warning("xgboost not installed. XGBoostClassifier will be unavailable. "
                    "Install with: pip install xgboost")


class ClassicalSVM:
    """
    Classical SVM with RBF kernel on PCA-reduced Mamba embeddings.
    Uses grid search to find optimal C and gamma.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = None
        self.training_time = 0.0
        self.best_params = {}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        grid_search: bool = True,
        verbose: bool = True,
    ) -> None:
        """
        Fit the SVM. Optionally runs grid search for hyperparameter tuning.
        """
        start_time = time.time()

        if grid_search:
            if verbose:
                logger.info("Running grid search for SVM hyperparameters...")

            param_grid = {
                "C": [0.1, 1.0, 10.0, 100.0],
                "gamma": ["scale", "auto", 0.01, 0.1],
            }

            grid = GridSearchCV(
                SVC(kernel="rbf", probability=True, random_state=self.random_state),
                param_grid,
                cv=3,
                scoring="f1",
                n_jobs=-1,
                verbose=0,
            )
            grid.fit(X_train, y_train)
            self.model = grid.best_estimator_
            self.best_params = grid.best_params_

            if verbose:
                logger.info(f"Best SVM params: {self.best_params}")
        else:
            self.model = SVC(
                kernel="rbf", C=1.0, probability=True, random_state=self.random_state
            )
            self.model.fit(X_train, y_train)

        self.training_time = time.time() - start_time

        if verbose:
            logger.info(f"Classical SVM training complete in {self.training_time:.1f}s")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(abnormal) for each sample."""
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary predictions."""
        return self.model.predict(X)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Comprehensive evaluation metrics."""
        start_time = time.time()
        preds = self.model.predict(X_test)
        probas = self.model.predict_proba(X_test)[:, 1]
        inference_time = time.time() - start_time

        metrics = {
            "model": "Classical_SVM",
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "f1": float(f1_score(y_test, preds, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
            "training_time_s": self.training_time,
            "inference_time_s": inference_time,
            "best_params": self.best_params,
        }

        if len(np.unique(y_test)) > 1:
            metrics["auc_roc"] = float(roc_auc_score(y_test, probas))
        else:
            metrics["auc_roc"] = None

        metrics["probabilities"] = probas.tolist()
        return metrics

    def save(self, path: str):
        """Save the SVM model."""
        joblib.dump(self.model, path)
        logger.info(f"Classical SVM saved to {path}")

    def load(self, path: str):
        """Load the SVM model."""
        self.model = joblib.load(path)
        logger.info(f"Classical SVM loaded from {path}")


class XGBoostClassifier:
    """
    XGBoost classifier on PCA-reduced Mamba embeddings.
    Uses grid search for hyperparameter tuning.
    """

    def __init__(self, random_state: int = 42):
        if not HAS_XGBOOST:
            raise ImportError("xgboost is not installed. Install with: pip install xgboost")

        self.random_state = random_state
        self.model = None
        self.training_time = 0.0
        self.best_params = {}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        grid_search: bool = True,
        verbose: bool = True,
    ) -> None:
        """Fit XGBoost with optional grid search."""
        start_time = time.time()

        if grid_search:
            if verbose:
                logger.info("Running grid search for XGBoost hyperparameters...")

            # Auto-detect CUDA for XGBoost GPU acceleration
            xgb_device = "cuda" if torch.cuda.is_available() else "cpu"
            if xgb_device == "cuda":
                logger.info("XGBoost using CUDA GPU acceleration")
            else:
                logger.info("XGBoost using CPU")

            param_grid = {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1, 0.3],
                "subsample": [0.8, 1.0],
            }

            grid = GridSearchCV(
                xgb.XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    use_label_encoder=False,
                    random_state=self.random_state,
                    device=xgb_device,
                    verbosity=0,
                ),
                param_grid,
                cv=3,
                scoring="f1",
                n_jobs=-1,
                verbose=0,
            )
            grid.fit(X_train, y_train)
            self.model = grid.best_estimator_
            self.best_params = grid.best_params_

            if verbose:
                logger.info(f"Best XGBoost params: {self.best_params}")
        else:
            xgb_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                objective="binary:logistic",
                eval_metric="logloss",
                use_label_encoder=False,
                random_state=self.random_state,
                device=xgb_device,
                verbosity=0,
            )
            self.model.fit(X_train, y_train)

        self.training_time = time.time() - start_time

        if verbose:
            logger.info(f"XGBoost training complete in {self.training_time:.1f}s")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(abnormal) for each sample."""
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary predictions."""
        return self.model.predict(X)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Comprehensive evaluation metrics."""
        start_time = time.time()
        preds = self.model.predict(X_test)
        probas = self.model.predict_proba(X_test)[:, 1]
        inference_time = time.time() - start_time

        metrics = {
            "model": "XGBoost",
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "f1": float(f1_score(y_test, preds, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
            "training_time_s": self.training_time,
            "inference_time_s": inference_time,
            "best_params": self.best_params,
        }

        if len(np.unique(y_test)) > 1:
            metrics["auc_roc"] = float(roc_auc_score(y_test, probas))
        else:
            metrics["auc_roc"] = None

        metrics["probabilities"] = probas.tolist()
        return metrics

    def save(self, path: str):
        """Save the XGBoost model."""
        joblib.dump(self.model, path)
        logger.info(f"XGBoost saved to {path}")

    def load(self, path: str):
        """Load the XGBoost model."""
        self.model = joblib.load(path)
        logger.info(f"XGBoost loaded from {path}")
