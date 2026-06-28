import sys
import os
import torch
import torch.nn.functional as F
import time
import gc
import numpy as np
import logging
from typing import Dict, Any

# Configure internal logger
logger = logging.getLogger("Inference-Engine")

# Ensure we can import from src.models
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.vision_mamba import EmbryoVisionMamba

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

    def _initialize(self, weights_path: str = "D:/mnt/d/embryogen4d/models/checkpoints/best_model.pth"):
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

        # 4. Explicit Memory Cleanup (Anti-Leak)
        del logits, probs, volumetric_stack, motion_map, tensor_9d
        torch.cuda.empty_cache()
        gc.collect()

        return {
            "stage": predicted_stage,
            "confidence": confidence,
            "all_probabilities": all_probs,
            "optical_flow_magnitude": optical_flow_magnitude,
            "latency_ms": latency_ms
        }
