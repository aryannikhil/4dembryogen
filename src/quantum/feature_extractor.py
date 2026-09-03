"""
Feature Extractor: Frozen Vision Mamba → 192-d Embeddings → PCA → N-d
=====================================================================
Extracts spatial-temporal embeddings from the trained EmbryoVisionMamba model,
maps 17-class labels to binary (normal/abnormal), and applies PCA reduction.

Usage:
    python -m src.quantum.feature_extractor --config config.yaml
"""

import os
import sys
import argparse
import numpy as np
import torch
import yaml
import logging
from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import joblib

# Ensure project root is importable
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.models.dataset import EmbryoDataset
from src.models.vision_mamba import EmbryoVisionMamba

logger = logging.getLogger("QuantumFeatureExtractor")
logging.basicConfig(level=logging.INFO, format="%(name)s | %(levelname)s | %(message)s")


class MambaFeatureExtractor:
    """
    Wraps a frozen EmbryoVisionMamba model to extract penultimate-layer
    embeddings (192-d mean-pooled output before classification head).
    """

    def __init__(self, weights_path: str, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading EmbryoVisionMamba on {self.device}...")

        self.model = EmbryoVisionMamba(num_classes=17, embed_dim=192, depth=12)

        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

        state_dict = torch.load(weights_path, map_location=self.device)
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        self.model.load_state_dict(state_dict, strict=False)

        self.model = self.model.to(self.device)
        self.model.eval()

        # Freeze all parameters — no gradients needed
        for param in self.model.parameters():
            param.requires_grad = False

        # Storage for hooked embeddings
        self._embeddings = None

        # Register forward hook on norm_final to capture pre-head features
        self.model.norm_final.register_forward_hook(self._hook_fn)

        logger.info("Model loaded and frozen. Forward hook registered on norm_final.")

    def _hook_fn(self, module, input, output):
        """Captures the 192-d mean-pooled embedding before the classification head."""
        # norm_final output is already (B, 192)
        self._embeddings = output.detach().cpu().numpy()

    @torch.no_grad()
    def extract_batch(self, volumetric_stack: torch.Tensor, motion_map: torch.Tensor) -> np.ndarray:
        """
        Run a forward pass and return the hooked 192-d embeddings.
        The classification head still runs but its output is discarded.
        """
        vols = volumetric_stack.to(self.device)
        motion = motion_map.to(self.device)

        with torch.amp.autocast('cuda', enabled=self.device.type == 'cuda'):
            _ = self.model(vols, motion)  # triggers hook

        return self._embeddings  # (B, 192)


def build_binary_labels(labels: np.ndarray, abnormal_stages: list, stage_list: list) -> np.ndarray:
    """
    Convert 17-class integer labels to binary: 0 = normal, 1 = abnormal.
    
    Args:
        labels: Array of integer class indices
        abnormal_stages: List of stage name strings considered abnormal (e.g., ["tDiscard"])
        stage_list: Full list of stage names matching index order
    
    Returns:
        Binary label array (0/1)
    """
    abnormal_indices = set()
    for stage_name in abnormal_stages:
        if stage_name in stage_list:
            abnormal_indices.add(stage_list.index(stage_name))
        else:
            logger.warning(f"Abnormal stage '{stage_name}' not found in stage list, skipping.")

    binary = np.array([1 if lbl in abnormal_indices else 0 for lbl in labels], dtype=np.int64)
    n_abnormal = int(binary.sum())
    n_normal = len(binary) - n_abnormal
    logger.info(f"Binary labels: {n_normal} normal, {n_abnormal} abnormal "
                f"({100.0 * n_abnormal / len(binary):.1f}% abnormal)")
    return binary


def extract_features_from_loader(extractor: MambaFeatureExtractor, loader: DataLoader) -> tuple:
    """
    Extract all embeddings and labels from a DataLoader.
    Returns (embeddings_array, labels_array).
    """
    all_embeddings = []
    all_labels = []

    for batch in tqdm(loader, desc="Extracting embeddings"):
        vols = batch["volumetric_stack"]
        motion = batch["motion_map"]
        labels = batch["label"].numpy()

        embeddings = extractor.extract_batch(vols, motion)
        all_embeddings.append(embeddings)
        all_labels.append(labels)

    return np.concatenate(all_embeddings, axis=0), np.concatenate(all_labels, axis=0)


def main(config_path: str):
    # Load config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    quantum_cfg = config.get("quantum", {})
    n_components = quantum_cfg.get("n_pca_components", 8)
    abnormal_stages = quantum_cfg.get("abnormal_stages", ["tDiscard"])
    results_dir = quantum_cfg.get("results_dir", "quantum_results")
    features_path = quantum_cfg.get("features_path", os.path.join(results_dir, "embeddings.npz"))
    weights_path = config.get("backend", {}).get("weights_path",
                   "D:/4dembryogen/models/checkpoints/best_model.pth")

    os.makedirs(results_dir, exist_ok=True)

    # Stage list (must match dataset and inference engine)
    stages = ['tPB2', 'tPNa', 'tPNf', 't2', 't3', 't4', 't5', 't6', 't7', 't8',
              't9+', 'tM', 'tSB', 'tB', 'tEB', 'tHB', 'tDiscard']

    # Initialize feature extractor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = MambaFeatureExtractor(weights_path=weights_path, device=device)

    # Load datasets
    h5_path = config["data"]["h5_path"]
    train_csv = config["data"]["train_csv"]
    val_csv = config["data"]["val_csv"]

    logger.info("Loading training dataset...")
    train_ds = EmbryoDataset(h5_path, train_csv)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)

    logger.info("Loading validation dataset...")
    val_ds = EmbryoDataset(h5_path, val_csv)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)

    # Extract embeddings
    logger.info("Extracting training embeddings...")
    X_train_raw, y_train_multi = extract_features_from_loader(extractor, train_loader)

    logger.info("Extracting validation embeddings...")
    X_val_raw, y_val_multi = extract_features_from_loader(extractor, val_loader)

    logger.info(f"Raw embeddings: train={X_train_raw.shape}, val={X_val_raw.shape}")

    # Convert to binary labels
    y_train = build_binary_labels(y_train_multi, abnormal_stages, stages)
    y_val = build_binary_labels(y_val_multi, abnormal_stages, stages)

    # Standardize before PCA
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)

    # PCA dimensionality reduction
    n_components = min(n_components, X_train_scaled.shape[1], X_train_scaled.shape[0])
    logger.info(f"Applying PCA: 192-d → {n_components}-d")

    pca = PCA(n_components=n_components, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_val_pca = pca.transform(X_val_scaled)

    explained_var = pca.explained_variance_ratio_.sum()
    logger.info(f"PCA explained variance: {explained_var:.4f} ({100*explained_var:.1f}%)")

    # Save everything
    np.savez_compressed(
        features_path,
        X_train_pca=X_train_pca,
        y_train=y_train,
        X_val_pca=X_val_pca,
        y_val=y_val,
        X_train_raw=X_train_raw,
        X_val_raw=X_val_raw,
        y_train_multi=y_train_multi,
        y_val_multi=y_val_multi,
        pca_explained_variance=pca.explained_variance_ratio_,
        pca_components=pca.components_,
    )
    logger.info(f"Saved embeddings to {features_path}")

    # Save PCA and scaler models for inference-time use
    pca_model_path = os.path.join(results_dir, "pca_model.joblib")
    scaler_model_path = os.path.join(results_dir, "scaler_model.joblib")
    joblib.dump(pca, pca_model_path)
    joblib.dump(scaler, scaler_model_path)
    logger.info(f"Saved PCA model to {pca_model_path}")
    logger.info(f"Saved Scaler model to {scaler_model_path}")

    logger.info("Feature extraction complete.")
    return features_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract Mamba embeddings for quantum pipeline")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    args = parser.parse_args()
    main(args.config)
