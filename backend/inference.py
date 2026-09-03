import sys
import os
import torch
import torch.nn.functional as F
import time
import gc
import numpy as np
import logging
import json
from typing import Dict, Any, Optional

# Configure internal logger
logger = logging.getLogger("Inference-Engine")

# Ensure we can import from src.models
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.vision_mamba import EmbryoVisionMamba

# Quantum inference dependencies (optional — graceful fallback)
try:
    import joblib
    from pennylane import numpy as pnp
    HAS_QUANTUM_DEPS = True
except ImportError:
    HAS_QUANTUM_DEPS = False
    logger.info("Quantum dependencies not available. Quantum predictions will be disabled.")

class InferenceException(Exception):
    pass

class InferenceEngine:
    _instance = None

    def __new__(cls, *args, **kwargs):
        # Singleton Pattern: ensure model weights are loaded exactly once
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize(*args, **kwargs)
        return cls._instance

    def _initialize(self, weights_path: str = "D:/4dembryogen/models/checkpoints/best_model.pth"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for production inference engine.")
        self.device = torch.device("cuda:0")
        print(f"Initializing InferenceEngine on {self.device}...")
        
        # Define class mapping to match the 17 stages
        # 17-Stage Canonical Mapping — must match frontend types.ts CANONICAL_STAGES
        self.stages = ['tPB2', 'tPNa', 'tPNf', 't2', 't3', 't4', 't5', 't6', 't7', 't8',
                       't9+', 'tM', 'tSB', 'tB', 'tEB', 'tHB', 'tDiscard']
                       
        try:
            # 1. Mamba Backbone Integration
            self.model = EmbryoVisionMamba(num_classes=17, embed_dim=192, depth=12)
            
            # Enforce checkpoint existence (no dummy weights generation)
            if not os.path.exists(weights_path):
                raise FileNotFoundError(f"Model checkpoint not found at {weights_path}. Production mode requires real model weights.")

            # Load weights
            state_dict = torch.load(weights_path, map_location=self.device)
            # Handle possible dataparallel state dicts
            if 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
            self.model.load_state_dict(state_dict, strict=False)

            # 2. Half-Precision (FP16)
            self.model = self.model.to(self.device).half()
            self.model.eval()
            print("Model weights loaded and optimized with FP16 successfully.")
        except Exception as e:
            raise InferenceException(f"Weight Mismatch or Load Error: {str(e)}")

        # ── Quantum Abnormality Prediction Setup ───────────────────────────
        self._quantum_enabled = False
        self._pca_model = None
        self._scaler_model = None
        self._vqc_weights = None
        self._vqc_bias = None
        self._vqc_circuit = None
        self._embedding_cache = None

        # Register forward hook to capture Mamba embeddings for quantum pipeline
        self.model.norm_final.register_forward_hook(self._embedding_hook)

        # Attempt to load quantum models
        self._load_quantum_models()

    def _embedding_hook(self, module, input, output):
        """Capture the pre-head 192-d embedding from norm_final."""
        # output shape: (B, 192)
        self._embedding_cache = output.detach().cpu().float().numpy()

    def _load_quantum_models(self):
        """
        Try to load PCA, Scaler, and VQC models for quantum abnormality prediction.
        If any model is missing, quantum predictions are gracefully disabled.
        """
        if not HAS_QUANTUM_DEPS:
            return

        try:
            import yaml
            with open("config.yaml", "r") as f:
                config = yaml.safe_load(f)
            
            quantum_cfg = config.get("quantum", {})
            results_dir = quantum_cfg.get("results_dir", "quantum_results")
            self._abnormal_threshold = quantum_cfg.get("abnormal_threshold", 0.5)
            n_pca = quantum_cfg.get("n_pca_components", 8)
            n_layers = quantum_cfg.get("vqc_layers", 3)

            pca_path = os.path.join(results_dir, "pca_model.joblib")
            scaler_path = os.path.join(results_dir, "scaler_model.joblib")
            vqc_path = os.path.join(results_dir, "vqc_checkpoint.json")

            if not all(os.path.exists(p) for p in [pca_path, scaler_path, vqc_path]):
                logger.info("Quantum models not yet trained. Quantum predictions disabled. "
                            "Run: python -m src.quantum.feature_extractor && python -m src.quantum.benchmark")
                return

            self._pca_model = joblib.load(pca_path)
            self._scaler_model = joblib.load(scaler_path)

            # Load VQC weights
            with open(vqc_path, "r") as f:
                vqc_data = json.load(f)

            self._vqc_weights = pnp.array(vqc_data["weights"], requires_grad=False)
            self._vqc_bias = float(vqc_data["bias"])

            # Build the VQC circuit (must match training architecture)
            import pennylane as qml
            dev = qml.device("default.qubit", wires=n_pca)

            @qml.qnode(dev, interface="autograd")
            def circuit(inputs, weights):
                qml.AngleEmbedding(inputs, wires=range(n_pca), rotation="Y")
                qml.StronglyEntanglingLayers(weights, wires=range(n_pca))
                return qml.expval(qml.PauliZ(0))

            self._vqc_circuit = circuit
            self._quantum_enabled = True
            logger.info("Quantum abnormality prediction ENABLED (VQC loaded successfully)")

        except Exception as e:
            logger.warning(f"Failed to load quantum models: {e}. Quantum predictions disabled.")
            self._quantum_enabled = False

    def _predict_quantum_abnormality(self) -> Optional[Dict[str, Any]]:
        """
        Run quantum abnormality prediction on the cached embedding.
        Returns None if quantum pipeline is disabled.
        """
        if not self._quantum_enabled or self._embedding_cache is None:
            return None

        try:
            # Apply stored scaler and PCA
            embedding = self._embedding_cache  # (1, 192)
            scaled = self._scaler_model.transform(embedding)
            pca_features = self._pca_model.transform(scaled)  # (1, n_pca)

            # Run VQC inference
            x = pnp.array(pca_features[0], requires_grad=False)
            raw = float(self._vqc_circuit(x, self._vqc_weights)) + self._vqc_bias
            confidence = 1.0 / (1.0 + np.exp(-raw))  # sigmoid

            prediction = "abnormal" if confidence >= self._abnormal_threshold else "normal"

            return {
                "prediction": prediction,
                "confidence": round(float(confidence), 4),
                "model": "vqc",
                "n_qubits": int(pca_features.shape[1]),
            }

        except Exception as e:
            logger.warning(f"Quantum inference failed: {e}")
            return None

    def predict(self, tensor_9d: torch.Tensor) -> Dict[str, Any]:
        """
        Runs inference on the [1, 9, 224, 224] assembled tensor.
        Splits it locally to pass to EmbryoVisionMamba as expected.
        """
        # Diagnostic check
        expected_shape = (1, 9, 224, 224)
        if tuple(tensor_9d.shape) != expected_shape:
            raise InferenceException(f"Invalid Image/Tensor Dimensions. Expected {expected_shape}, got {tuple(tensor_9d.shape)}")

        # Split back to volumetric [1, 7, 224, 224] and motion [1, 2, 224, 224]
        volumetric_stack = tensor_9d[:, :7, :, :].to(self.device).half()
        motion_map = tensor_9d[:, 7:, :, :].to(self.device).half()

        # Compute optical flow magnitude from the motion tensor (L2 norm, mean over spatial)
        optical_flow_magnitude = float(
            torch.norm(motion_map.float(), dim=1).mean().cpu().item()
        )

        start_time = time.time()
        
        try:
            # 3. Optimization with torch.inference_mode and amp.autocast
            with torch.inference_mode():
                with torch.amp.autocast('cuda'):
                    logits = self.model(volumetric_stack, motion_map)
                    
            # Process output probabilities
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().float().numpy()
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                raise InferenceException("CUDA OOM: GPU memory exhausted during inference.")
            else:
                raise InferenceException(f"Model Execution Error: {str(e)}")

        latency_ms = (time.time() - start_time) * 1000.0

        # Create results dictionary
        confidence_idx = int(np.argmax(probs))
        predicted_stage = self.stages[confidence_idx]
        confidence = float(probs[confidence_idx])

        all_probs = {self.stages[i]: float(probs[i]) for i in range(len(self.stages))}

        # ── Quantum Abnormality Prediction (non-blocking) ──────────────────
        # Uses the embedding captured by the forward hook during the Mamba pass
        quantum_result = self._predict_quantum_abnormality()

        # 4. Explicit Memory Cleanup (Anti-Leak)
        del logits, probs, volumetric_stack, motion_map, tensor_9d
        self._embedding_cache = None  # Clear cached embedding
        torch.cuda.empty_cache()
        gc.collect()

        result = {
            "stage": predicted_stage,
            "confidence": confidence,
            "all_probabilities": all_probs,
            "optical_flow_magnitude": optical_flow_magnitude,
            "latency_ms": latency_ms
        }

        # Add quantum prediction if available
        if quantum_result is not None:
            result["quantum_abnormality"] = quantum_result

        return result

