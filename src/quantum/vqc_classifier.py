"""
Variational Quantum Classifier (VQC) for Binary Abnormal-Development Prediction
=================================================================================
PennyLane-based VQC with AngleEmbedding + StronglyEntanglingLayers.
Uses PyTorch interface with CUDA-backed parameter optimization.
Operates on PCA-reduced Mamba embeddings.

Usage:
    from src.quantum.vqc_classifier import VQCClassifier
    vqc = VQCClassifier(n_qubits=8, n_layers=3, lr=0.01, device="cuda")
    vqc.fit(X_train, y_train, epochs=50)
    metrics = vqc.evaluate(X_test, y_test)
"""

import os
import numpy as np
import logging
import time
import json
from typing import Dict, Any, Optional

import torch
import torch.nn as nn

import pennylane as qml

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

logger = logging.getLogger("VQCClassifier")
logging.basicConfig(level=logging.INFO, format="%(name)s | %(levelname)s | %(message)s")


def _select_qml_device(n_qubits: int):
    """
    Select the fastest available PennyLane simulator.
    Priority: lightning.gpu (CUDA) → lightning.qubit (fast CPU) → default.qubit
    """
    # Try lightning.gpu first (CUDA-accelerated via cuQuantum)
    if torch.cuda.is_available():
        try:
            dev = qml.device("lightning.gpu", wires=n_qubits)
            logger.info(f"Using lightning.gpu (CUDA) simulator with {n_qubits} qubits")
            return dev
        except Exception:
            pass

    # Try lightning.qubit (fast C++-based CPU simulator)
    try:
        dev = qml.device("lightning.qubit", wires=n_qubits)
        logger.info(f"Using lightning.qubit (fast CPU) simulator with {n_qubits} qubits")
        return dev
    except Exception:
        pass

    # Fallback to default.qubit
    dev = qml.device("default.qubit", wires=n_qubits)
    logger.info(f"Using default.qubit simulator with {n_qubits} qubits")
    return dev


class VQCCircuit(nn.Module):
    """
    PyTorch nn.Module wrapping a PennyLane VQC circuit.
    This allows CUDA-backed gradient computation via PyTorch autograd,
    while the quantum simulation runs on the selected PennyLane backend.
    """

    def __init__(self, n_qubits: int, n_layers: int):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Trainable quantum weights as PyTorch Parameters (live on CUDA if .to(device))
        weight_shape = qml.StronglyEntanglingLayers.shape(
            n_layers=n_layers, n_wires=n_qubits
        )
        self.q_weights = nn.Parameter(torch.randn(*weight_shape) * 0.1)
        self.q_bias = nn.Parameter(torch.zeros(1))

        # PennyLane QNode with torch interface for CUDA-backed autograd
        dev = _select_qml_device(n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop"
                    if dev.name == "default.qubit" else "adjoint")
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return qml.expval(qml.PauliZ(0))

        self.circuit = circuit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for a batch of inputs.
        x: (B, n_qubits)  →  output: (B,) raw logits
        """
        batch_size = x.shape[0]
        outputs = []
        for i in range(batch_size):
            raw = self.circuit(x[i], self.q_weights)
            outputs.append(raw)
        logits = torch.stack(outputs) + self.q_bias
        return logits


class VQCClassifier:
    """
    Variational Quantum Classifier using PennyLane + PyTorch (CUDA-accelerated).
    
    Architecture:
        AngleEmbedding(x, wires) → StronglyEntanglingLayers(weights, wires) → ⟨Z₀⟩
    
    The expectation value of PauliZ on qubit 0 is mapped to [0, 1] via sigmoid
    for binary classification (normal=0, abnormal=1).
    
    CUDA Acceleration:
        - PyTorch optimizer and loss computation run on CUDA
        - Parameter gradients computed via PyTorch autograd on GPU
        - Quantum circuit simulation uses lightning.gpu if cuQuantum is available,
          otherwise lightning.qubit (fast CPU), otherwise default.qubit
    """

    def __init__(
        self,
        n_qubits: int = 8,
        n_layers: int = 3,
        lr: float = 0.01,
        batch_size: int = 32,
        device: str = "cuda",
        random_state: int = 42,
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.lr = lr
        self.batch_size = batch_size
        self.random_state = random_state

        # Resolve CUDA device
        if device == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
            logger.info(f"VQC optimizer running on CUDA ({torch.cuda.get_device_name(0)})")
        else:
            self.device = torch.device("cpu")
            if device == "cuda":
                logger.warning("CUDA requested but not available. Falling back to CPU.")
            else:
                logger.info("VQC optimizer running on CPU")

        torch.manual_seed(random_state)

        # Build circuit as nn.Module and move to device
        self.model = VQCCircuit(n_qubits, n_layers).to(self.device)

        # PyTorch optimizer (runs on CUDA)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        # Loss function
        self.criterion = nn.BCEWithLogitsLoss()

        # Training history
        self.history = {"loss": [], "accuracy": []}
        self.training_time = 0.0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 50,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> Dict[str, list]:
        """
        Train the VQC with PyTorch optimizer on CUDA.

        Args:
            X_train: PCA-reduced features, shape (N, n_qubits)
            y_train: Binary labels, shape (N,)
            epochs: Number of training epochs
            X_val: Optional validation features
            y_val: Optional validation labels
            verbose: Print progress

        Returns:
            Training history dict with 'loss' and 'accuracy' lists
        """
        # Move data to tensors on the target device
        X_tensor = torch.tensor(X_train, dtype=torch.float32, device=self.device)
        y_tensor = torch.tensor(y_train, dtype=torch.float32, device=self.device)

        n_samples = len(X_train)
        self.history = {"loss": [], "accuracy": [], "val_accuracy": []}

        start_time = time.time()

        for epoch in range(epochs):
            self.model.train()

            # Shuffle
            perm = torch.randperm(n_samples, device=self.device)
            X_shuffled = X_tensor[perm]
            y_shuffled = y_tensor[perm]

            epoch_loss = 0.0
            n_batches = 0

            # Mini-batch training
            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                self.optimizer.zero_grad()

                # Forward pass (quantum circuit + bias)
                logits = self.model(X_batch)  # (B,)

                # BCE loss with logits (numerically stable)
                loss = self.criterion(logits, y_batch)

                # Backward pass (gradients computed via PyTorch autograd on CUDA)
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            self.history["loss"].append(avg_loss)

            # Training accuracy
            train_preds = self.predict(X_train)
            train_acc = float(accuracy_score(y_train, train_preds))
            self.history["accuracy"].append(train_acc)

            # Validation accuracy
            val_acc_str = ""
            if X_val is not None and y_val is not None:
                val_preds = self.predict(X_val)
                val_acc = float(accuracy_score(y_val, val_preds))
                self.history["val_accuracy"].append(val_acc)
                val_acc_str = f" | Val Acc: {val_acc:.4f}"

            if verbose and (epoch + 1) % 5 == 0:
                logger.info(
                    f"Epoch {epoch+1}/{epochs} — Loss: {avg_loss:.4f} "
                    f"| Train Acc: {train_acc:.4f}{val_acc_str}"
                )

        self.training_time = time.time() - start_time
        logger.info(f"VQC training complete in {self.training_time:.1f}s "
                     f"(device: {self.device})")

        return self.history

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict abnormality probability for each sample.
        Returns array of shape (N,) with values in [0, 1].
        """
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)

        probas = []
        for start in range(0, len(X_tensor), self.batch_size):
            end = min(start + self.batch_size, len(X_tensor))
            batch = X_tensor[start:end]
            logits = self.model(batch)
            probs = torch.sigmoid(logits).cpu().numpy()
            probas.append(probs)

        return np.concatenate(probas)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels."""
        probas = self.predict_proba(X)
        return (probas >= threshold).astype(int)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
        """
        Evaluate on test data, returning comprehensive metrics.
        """
        start_time = time.time()
        probas = self.predict_proba(X_test)
        preds = (probas >= threshold).astype(int)
        inference_time = time.time() - start_time

        metrics = {
            "model": "VQC",
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "f1": float(f1_score(y_test, preds, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
            "training_time_s": self.training_time,
            "inference_time_s": inference_time,
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
            "device": str(self.device),
        }

        # AUC-ROC (requires both classes present)
        if len(np.unique(y_test)) > 1:
            metrics["auc_roc"] = float(roc_auc_score(y_test, probas))
        else:
            metrics["auc_roc"] = None
            logger.warning("Only one class present in y_test, AUC-ROC not computed.")

        metrics["probabilities"] = probas.tolist()

        return metrics

    def save(self, path: str):
        """Save VQC weights and config."""
        self.model.eval()

        # Extract weights from PyTorch parameters
        q_weights = self.model.q_weights.detach().cpu().numpy().tolist()
        q_bias = float(self.model.q_bias.detach().cpu().item())

        data = {
            "weights": q_weights,
            "bias": q_bias,
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
            "lr": self.lr,
            "device": str(self.device),
            "training_time": self.training_time,
            "history": {k: [float(v) for v in vals] for k, vals in self.history.items()},
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"VQC model saved to {path}")

    def load(self, path: str):
        """Load VQC weights from checkpoint."""
        with open(path, "r") as f:
            data = json.load(f)

        weights_tensor = torch.tensor(data["weights"], dtype=torch.float32, device=self.device)
        bias_tensor = torch.tensor([data["bias"]], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            self.model.q_weights.copy_(weights_tensor)
            self.model.q_bias.copy_(bias_tensor)

        self.training_time = data.get("training_time", 0.0)
        self.history = data.get("history", {"loss": [], "accuracy": []})
        logger.info(f"VQC model loaded from {path} (device: {self.device})")
