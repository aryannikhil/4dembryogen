"""
Quantum SVM (QSVM) Classifier for Binary Abnormal-Development Prediction
==========================================================================
Uses PennyLane quantum kernel estimation with a ZZ-feature-map-style
encoding circuit, combined with sklearn's SVC(kernel='precomputed').

Usage:
    from src.quantum.qsvm_classifier import QSVMClassifier
    qsvm = QSVMClassifier(n_qubits=8)
    qsvm.fit(X_train, y_train)
    metrics = qsvm.evaluate(X_test, y_test)
"""

import os
import numpy as np
import logging
import time
import json
from typing import Dict, Any

import torch
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
import joblib

logger = logging.getLogger("QSVMClassifier")
logging.basicConfig(level=logging.INFO, format="%(name)s | %(levelname)s | %(message)s")


def _select_qml_device(n_qubits: int):
    """
    Select the fastest available PennyLane simulator.
    Priority: lightning.gpu (CUDA) → lightning.qubit (fast CPU) → default.qubit
    """
    if torch.cuda.is_available():
        try:
            dev = qml.device("lightning.gpu", wires=n_qubits)
            logger.info(f"QSVM using lightning.gpu (CUDA) simulator with {n_qubits} qubits")
            return dev
        except Exception:
            pass

    try:
        dev = qml.device("lightning.qubit", wires=n_qubits)
        logger.info(f"QSVM using lightning.qubit (fast CPU) simulator with {n_qubits} qubits")
        return dev
    except Exception:
        pass

    dev = qml.device("default.qubit", wires=n_qubits)
    logger.info(f"QSVM using default.qubit simulator with {n_qubits} qubits")
    return dev


class QSVMClassifier:
    """
    Quantum Kernel SVM using PennyLane.
    
    Quantum Kernel Circuit (ZZ Feature Map style):
        1. Hadamard on all qubits
        2. RZ(x_i) encoding on each qubit
        3. CNOT + RZ(x_i * x_j) entangling layer for adjacent pairs
        4. Repeat encoding + entanglement (depth=2 by default)
    
    The kernel K(x1, x2) = |⟨0|U†(x2)U(x1)|0⟩|² is computed via
    PennyLane's kernel estimation and fed to sklearn SVC.
    """

    def __init__(
        self,
        n_qubits: int = 8,
        kernel_type: str = "zz",
        reps: int = 2,
        C: float = 1.0,
        random_state: int = 42,
    ):
        self.n_qubits = n_qubits
        self.kernel_type = kernel_type
        self.reps = reps
        self.C = C
        self.random_state = random_state

        # PennyLane device (auto-selects fastest available)
        self.dev = _select_qml_device(n_qubits)

        # Build the feature map circuit as a projector
        self._build_kernel()

        # SVM will be fitted on precomputed kernel
        self.svc = SVC(
            kernel="precomputed",
            C=C,
            probability=True,
            random_state=random_state,
        )

        # Stored training data (needed for kernel computation at test time)
        self.X_train = None
        self.training_time = 0.0
        self.kernel_compute_time = 0.0

    def _build_kernel(self):
        """Build the quantum kernel using PennyLane's adjoint kernel method."""
        n_qubits = self.n_qubits
        reps = self.reps

        @qml.qnode(self.dev, interface="autograd")
        def kernel_circuit(x1, x2):
            """
            Computes |⟨0|U†(x2)U(x1)|0⟩|² using the adjoint method.
            """
            # Apply U(x1)
            for _ in range(reps):
                for i in range(n_qubits):
                    qml.Hadamard(wires=i)
                    qml.RZ(x1[i], wires=i)
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                    qml.RZ(x1[i] * x1[i + 1], wires=i + 1)
                    qml.CNOT(wires=[i, i + 1])

            # Apply U†(x2) via adjoint
            for _ in range(reps):
                for i in range(n_qubits - 2, -1, -1):
                    qml.CNOT(wires=[i, i + 1])
                    qml.RZ(-x2[i] * x2[i + 1], wires=i + 1)
                    qml.CNOT(wires=[i, i + 1])
                for i in range(n_qubits - 1, -1, -1):
                    qml.RZ(-x2[i], wires=i)
                    qml.Hadamard(wires=i)

            return qml.probs(wires=range(n_qubits))

        self._kernel_circuit = kernel_circuit

    def _compute_kernel_entry(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """Compute a single kernel matrix entry K(x1, x2)."""
        probs = self._kernel_circuit(
            pnp.array(x1, requires_grad=False),
            pnp.array(x2, requires_grad=False)
        )
        # Probability of measuring |0...0⟩ state = fidelity
        return float(probs[0])

    def _compute_kernel_matrix(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """
        Compute the full kernel matrix K[i,j] = K(X1[i], X2[j]).
        """
        n1, n2 = len(X1), len(X2)
        K = np.zeros((n1, n2))

        total = n1 * n2
        computed = 0

        start = time.time()
        for i in range(n1):
            for j in range(n2):
                K[i, j] = self._compute_kernel_entry(X1[i], X2[j])
                computed += 1
                if computed % 500 == 0:
                    elapsed = time.time() - start
                    rate = computed / elapsed
                    eta = (total - computed) / rate if rate > 0 else 0
                    logger.info(f"  Kernel: {computed}/{total} entries "
                                f"({100*computed/total:.1f}%) — ETA: {eta:.0f}s")

        self.kernel_compute_time = time.time() - start
        return K

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, verbose: bool = True) -> None:
        """
        Fit the QSVM.
        1. Compute quantum kernel matrix on training data
        2. Train sklearn SVC with precomputed kernel
        """
        self.X_train = X_train.copy()

        if verbose:
            logger.info(f"Computing training kernel matrix ({len(X_train)}×{len(X_train)})...")

        start_time = time.time()

        K_train = self._compute_kernel_matrix(X_train, X_train)

        # Ensure symmetry and PSD
        K_train = (K_train + K_train.T) / 2
        np.fill_diagonal(K_train, 1.0)

        if verbose:
            logger.info(f"Kernel matrix computed in {self.kernel_compute_time:.1f}s")
            logger.info("Training SVC on quantum kernel...")

        self.svc.fit(K_train, y_train)
        self.training_time = time.time() - start_time

        if verbose:
            logger.info(f"QSVM training complete in {self.training_time:.1f}s")

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        """
        Predict probabilities for test samples.
        Returns P(abnormal) for each sample, shape (N,).
        """
        K_test = self._compute_kernel_matrix(X_test, self.X_train)
        probas = self.svc.predict_proba(K_test)
        # Return probability of class 1 (abnormal)
        return probas[:, 1]

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Predict binary labels for test samples."""
        K_test = self._compute_kernel_matrix(X_test, self.X_train)
        return self.svc.predict(K_test)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Evaluate on test data with comprehensive metrics."""
        start_time = time.time()

        K_test = self._compute_kernel_matrix(X_test, self.X_train)
        preds = self.svc.predict(K_test)
        probas = self.svc.predict_proba(K_test)[:, 1]

        inference_time = time.time() - start_time

        metrics = {
            "model": "QSVM",
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "f1": float(f1_score(y_test, preds, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
            "training_time_s": self.training_time,
            "kernel_compute_time_s": self.kernel_compute_time,
            "inference_time_s": inference_time,
            "n_qubits": self.n_qubits,
            "kernel_type": self.kernel_type,
            "reps": self.reps,
        }

        if len(np.unique(y_test)) > 1:
            metrics["auc_roc"] = float(roc_auc_score(y_test, probas))
        else:
            metrics["auc_roc"] = None
            logger.warning("Only one class in y_test, AUC-ROC not computed.")

        metrics["probabilities"] = probas.tolist()

        return metrics

    def save(self, dir_path: str):
        """Save QSVM model (SVC + training data)."""
        os.makedirs(dir_path, exist_ok=True)
        joblib.dump(self.svc, os.path.join(dir_path, "qsvm_svc.joblib"))
        np.save(os.path.join(dir_path, "qsvm_X_train.npy"), self.X_train)

        meta = {
            "n_qubits": self.n_qubits,
            "kernel_type": self.kernel_type,
            "reps": self.reps,
            "C": self.C,
            "training_time": self.training_time,
        }
        with open(os.path.join(dir_path, "qsvm_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        logger.info(f"QSVM model saved to {dir_path}")

    def load(self, dir_path: str):
        """Load QSVM model."""
        self.svc = joblib.load(os.path.join(dir_path, "qsvm_svc.joblib"))
        self.X_train = np.load(os.path.join(dir_path, "qsvm_X_train.npy"))

        with open(os.path.join(dir_path, "qsvm_meta.json"), "r") as f:
            meta = json.load(f)
        self.training_time = meta.get("training_time", 0.0)
        logger.info(f"QSVM model loaded from {dir_path}")
