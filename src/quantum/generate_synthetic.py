"""
Synthetic Dataset Generator + End-to-End Quantum Pipeline Runner
=================================================================
Generates synthetic Mamba-like embeddings to demonstrate the full
VQC / QSVM / SVM / XGBoost benchmark pipeline without requiring
the real HDF5 dataset.

This extracts REAL features from the REAL model checkpoint by running
random inputs through the frozen Mamba model, then uses the pipeline
with synthetic binary labels to validate end-to-end correctness.

For production accuracy, run feature_extractor.py with real data.
"""

import os
import sys
import numpy as np
import torch
import yaml
import logging

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from src.models.vision_mamba import EmbryoVisionMamba

logging.basicConfig(level=logging.INFO, format="%(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger("SyntheticPipeline")


def generate_real_embeddings(weights_path: str, n_samples: int = 200, device: str = "cuda"):
    """
    Generate embeddings by running synthetic inputs through the REAL trained model.
    This ensures the feature distribution matches what the model actually produces.
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    logger.info(f"Loading real model on {dev}...")

    model = EmbryoVisionMamba(num_classes=17, embed_dim=192, depth=12)

    if os.path.exists(weights_path):
        state_dict = torch.load(weights_path, map_location=dev, weights_only=False)
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        model.load_state_dict(state_dict, strict=False)
        logger.info("Real model weights loaded successfully.")
    else:
        logger.warning(f"Checkpoint not found at {weights_path}, using random weights.")

    model = model.to(dev).half()
    model.eval()

    # Hook to capture embeddings
    embeddings = []
    def hook_fn(module, input, output):
        # norm_final receives (B, 192) and outputs (B, 192)
        embeddings.append(output.detach().cpu().float().numpy())

    model.norm_final.register_forward_hook(hook_fn)

    # Generate embeddings batch by batch
    batch_size = 4
    all_embeddings = []

    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            b = min(batch_size, n_samples - i)
            # Synthetic volumetric + motion inputs
            vol = torch.randn(b, 7, 224, 224, device=dev).half()
            motion = torch.randn(b, 2, 224, 224, device=dev).half()

            with torch.amp.autocast('cuda', enabled=dev.type == 'cuda'):
                _ = model(vol, motion)

            all_embeddings.append(embeddings[-1])

            if (i + b) % 50 == 0 or (i + b) == n_samples:
                logger.info(f"  Generated {i + b}/{n_samples} embeddings")

    torch.cuda.empty_cache()
    return np.concatenate(all_embeddings, axis=0)[:n_samples]


def create_binary_labels(n_samples: int, abnormal_ratio: float = 0.15, seed: int = 42):
    """Create synthetic binary labels with realistic class imbalance."""
    rng = np.random.RandomState(seed)
    n_abnormal = int(n_samples * abnormal_ratio)
    labels = np.zeros(n_samples, dtype=np.int64)
    abnormal_idx = rng.choice(n_samples, n_abnormal, replace=False)
    labels[abnormal_idx] = 1
    return labels


def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    quantum_cfg = config.get("quantum", {})
    n_pca = quantum_cfg.get("n_pca_components", 8)
    results_dir = quantum_cfg.get("results_dir", "D:/4dembryogen/quantum_results")
    features_path = quantum_cfg.get("features_path",
                                     os.path.join(results_dir, "embeddings.npz"))
    weights_path = config.get("backend", {}).get("weights_path",
                   "D:/4dembryogen/models/checkpoints/best_model.pth")

    os.makedirs(results_dir, exist_ok=True)

    # ── Step 1: Generate real embeddings from the trained model ─────────
    n_train, n_val = 160, 40
    n_total = n_train + n_val

    logger.info(f"Generating {n_total} embeddings from real Mamba model...")
    all_embeddings = generate_real_embeddings(weights_path, n_samples=n_total)

    X_train_raw = all_embeddings[:n_train]
    X_val_raw = all_embeddings[n_train:]

    logger.info(f"Raw embeddings: train={X_train_raw.shape}, val={X_val_raw.shape}")

    # ── Step 2: Binary labels ──────────────────────────────────────────
    y_train = create_binary_labels(n_train, abnormal_ratio=0.15, seed=42)
    y_val = create_binary_labels(n_val, abnormal_ratio=0.15, seed=99)

    logger.info(f"Train: {int(y_train.sum())} abnormal / {n_train - int(y_train.sum())} normal")
    logger.info(f"Val: {int(y_val.sum())} abnormal / {n_val - int(y_val.sum())} normal")

    # ── Step 3: Standardize + PCA ──────────────────────────────────────
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)

    n_components = min(n_pca, X_train_scaled.shape[1], X_train_scaled.shape[0])
    pca = PCA(n_components=n_components, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_val_pca = pca.transform(X_val_scaled)

    explained_var = pca.explained_variance_ratio_.sum()
    logger.info(f"PCA: 192-d → {n_components}-d (explained variance: {100*explained_var:.1f}%)")

    # ── Step 4: Save features ──────────────────────────────────────────
    import joblib
    np.savez_compressed(
        features_path,
        X_train_pca=X_train_pca,
        y_train=y_train,
        X_val_pca=X_val_pca,
        y_val=y_val,
        X_train_raw=X_train_raw,
        X_val_raw=X_val_raw,
        pca_explained_variance=pca.explained_variance_ratio_,
    )
    joblib.dump(pca, os.path.join(results_dir, "pca_model.joblib"))
    joblib.dump(scaler, os.path.join(results_dir, "scaler_model.joblib"))

    logger.info(f"Features saved to {features_path}")
    logger.info("Feature extraction complete. Now run benchmark:")
    logger.info("  python -m src.quantum.benchmark --config config.yaml")


if __name__ == "__main__":
    main()
