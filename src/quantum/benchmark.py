"""
Benchmark Orchestrator: VQC vs QSVM vs Classical SVM vs XGBoost
=================================================================
Runs all 4 classifiers on the same PCA-reduced Mamba embeddings,
generates comparison tables, ROC curves, and confusion matrix grids.

Usage:
    python -m src.quantum.benchmark --config config.yaml
"""

import os
import sys
import argparse
import json
import logging
import time
import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from datetime import datetime

# Ensure project root is importable
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.quantum.vqc_classifier import VQCClassifier
from src.quantum.qsvm_classifier import QSVMClassifier
from src.quantum.classical_baselines import ClassicalSVM, XGBoostClassifier

logger = logging.getLogger("QuantumBenchmark")
logging.basicConfig(level=logging.INFO, format="%(name)s | %(levelname)s | %(message)s")


def load_features(features_path: str) -> dict:
    """Load the pre-extracted PCA features and binary labels."""
    logger.info(f"Loading features from {features_path}...")
    data = np.load(features_path, allow_pickle=True)

    result = {
        "X_train": data["X_train_pca"],
        "y_train": data["y_train"],
        "X_val": data["X_val_pca"],
        "y_val": data["y_val"],
    }

    logger.info(f"  Train: {result['X_train'].shape}, Val: {result['X_val'].shape}")
    logger.info(f"  Train labels: {int(result['y_train'].sum())} abnormal / "
                f"{len(result['y_train']) - int(result['y_train'].sum())} normal")
    logger.info(f"  Val labels: {int(result['y_val'].sum())} abnormal / "
                f"{len(result['y_val']) - int(result['y_val'].sum())} normal")

    return result


def plot_roc_curves(all_metrics: list, results_dir: str):
    """Plot overlaid ROC curves for all models."""
    plt.figure(figsize=(10, 8))

    colors = {"VQC": "#6366f1", "QSVM": "#ec4899", "Classical_SVM": "#10b981", "XGBoost": "#f59e0b"}

    for metrics in all_metrics:
        model_name = metrics["model"]
        if metrics.get("auc_roc") is None:
            continue

        probas = np.array(metrics.get("probabilities", []))
        y_test = np.array(metrics.get("_y_test", []))

        if len(probas) == 0 or len(y_test) == 0:
            continue

        fpr, tpr, _ = roc_curve(y_test, probas)
        roc_auc = auc(fpr, tpr)

        color = colors.get(model_name, "#6b7280")
        plt.plot(fpr, tpr, color=color, lw=2.5,
                 label=f"{model_name} (AUC = {roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label="Random Baseline")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=13)
    plt.ylabel("True Positive Rate", fontsize=13)
    plt.title("ROC Curves — Quantum vs Classical Classifiers\n(Abnormal Embryo Development Prediction)", fontsize=14)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(results_dir, "roc_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info(f"ROC curves saved to {path}")


def plot_confusion_matrices(all_metrics: list, results_dir: str):
    """Plot a 2x2 grid of confusion matrices."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Confusion Matrices — Quantum vs Classical", fontsize=15, fontweight="bold")

    cmap_map = {"VQC": "Purples", "QSVM": "RdPu", "Classical_SVM": "Greens", "XGBoost": "Oranges"}
    labels = ["Normal", "Abnormal"]

    for idx, metrics in enumerate(all_metrics[:4]):
        ax = axes[idx // 2][idx % 2]
        cm = np.array(metrics["confusion_matrix"])
        model_name = metrics["model"]

        cmap = cmap_map.get(model_name, "Blues")
        im = ax.imshow(cm, interpolation="nearest", cmap=cmap, aspect="auto")

        # Annotate cells
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=16, fontweight="bold",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{model_name}\nAcc: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}",
                      fontsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(results_dir, "confusion_matrices.png")
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info(f"Confusion matrices saved to {path}")


def plot_training_history(vqc_history: dict, results_dir: str):
    """Plot VQC training loss and accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(vqc_history.get("loss", [])) + 1)

    if vqc_history.get("loss"):
        ax1.plot(epochs, vqc_history["loss"], color="#6366f1", lw=2)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss (BCE)")
        ax1.set_title("VQC Training Loss")
        ax1.grid(True, alpha=0.3)

    if vqc_history.get("accuracy"):
        ax2.plot(epochs, vqc_history["accuracy"], color="#6366f1", lw=2, label="Train")
        if vqc_history.get("val_accuracy"):
            ax2.plot(epochs, vqc_history["val_accuracy"], color="#ec4899", lw=2, label="Val")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.set_title("VQC Accuracy")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(results_dir, "vqc_training_history.png")
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info(f"VQC training history saved to {path}")


def generate_comparison_table(all_metrics: list, results_dir: str):
    """Generate a markdown and CSV comparison table."""
    # Markdown
    header = "| Model | Accuracy | Precision | Recall | F1 | AUC-ROC | Train Time (s) | Inference Time (s) |"
    sep = "|-------|----------|-----------|--------|-----|---------|----------------|-------------------|"
    rows = [header, sep]

    for m in all_metrics:
        auc_val = f"{m['auc_roc']:.4f}" if m.get("auc_roc") is not None else "N/A"
        row = (f"| {m['model']} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
               f"{m['recall']:.4f} | {m['f1']:.4f} | {auc_val} | "
               f"{m['training_time_s']:.2f} | {m['inference_time_s']:.4f} |")
        rows.append(row)

    table_md = "\n".join(rows)

    # Save markdown
    md_path = os.path.join(results_dir, "benchmark_results.md")
    with open(md_path, "w") as f:
        f.write(f"# Quantum vs Classical Benchmark Results\n\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")
        f.write(table_md + "\n")
    logger.info(f"Markdown table saved to {md_path}")

    # Save CSV
    import csv
    csv_path = os.path.join(results_dir, "benchmark_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Accuracy", "Precision", "Recall", "F1",
                          "AUC-ROC", "Train_Time_s", "Inference_Time_s"])
        for m in all_metrics:
            writer.writerow([
                m["model"], m["accuracy"], m["precision"], m["recall"],
                m["f1"], m.get("auc_roc", "N/A"),
                m["training_time_s"], m["inference_time_s"]
            ])
    logger.info(f"CSV table saved to {csv_path}")

    # Print to console
    print("\n" + "=" * 80)
    print("QUANTUM vs CLASSICAL BENCHMARK RESULTS")
    print("=" * 80)
    print(table_md)
    print("=" * 80 + "\n")

    return table_md


def run_benchmark(config_path: str):
    """Main benchmark entry point."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    quantum_cfg = config.get("quantum", {})
    n_pca = quantum_cfg.get("n_pca_components", 8)
    vqc_layers = quantum_cfg.get("vqc_layers", 3)
    vqc_epochs = quantum_cfg.get("vqc_epochs", 50)
    vqc_lr = quantum_cfg.get("vqc_lr", 0.01)
    vqc_batch_size = quantum_cfg.get("vqc_batch_size", 32)
    results_dir = quantum_cfg.get("results_dir", "quantum_results")
    features_path = quantum_cfg.get("features_path",
                                     os.path.join(results_dir, "embeddings.npz"))

    os.makedirs(results_dir, exist_ok=True)

    # Load pre-extracted features
    data = load_features(features_path)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    all_metrics = []

    # Resolve compute device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Compute device: {device}" +
                (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    # ── 1. VQC ─────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("TRAINING: Variational Quantum Classifier (VQC)")
    logger.info("=" * 60)

    vqc = VQCClassifier(
        n_qubits=n_pca,
        n_layers=vqc_layers,
        lr=vqc_lr,
        batch_size=vqc_batch_size,
        device=device,
    )
    vqc_history = vqc.fit(X_train, y_train, epochs=vqc_epochs, X_val=X_val, y_val=y_val)
    vqc_metrics = vqc.evaluate(X_val, y_val)
    vqc_metrics["_y_test"] = y_val.tolist()

    vqc.save(os.path.join(results_dir, "vqc_checkpoint.json"))
    all_metrics.append(vqc_metrics)

    plot_training_history(vqc_history, results_dir)

    # ── 2. QSVM ───────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("TRAINING: Quantum SVM (QSVM)")
    logger.info("=" * 60)

    # Subsample for QSVM if dataset is large (kernel matrix is O(n²))
    max_qsvm_samples = 200  # Keep kernel matrix computation tractable
    if len(X_train) > max_qsvm_samples:
        logger.warning(f"Subsampling training data for QSVM: {len(X_train)} → {max_qsvm_samples}")
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X_train), max_qsvm_samples, replace=False)
        X_train_qsvm = X_train[idx]
        y_train_qsvm = y_train[idx]
    else:
        X_train_qsvm = X_train
        y_train_qsvm = y_train

    qsvm = QSVMClassifier(n_qubits=n_pca, kernel_type="zz")
    qsvm.fit(X_train_qsvm, y_train_qsvm)
    qsvm_metrics = qsvm.evaluate(X_val, y_val)
    qsvm_metrics["_y_test"] = y_val.tolist()

    qsvm.save(os.path.join(results_dir, "qsvm_model"))
    all_metrics.append(qsvm_metrics)

    # ── 3. Classical SVM ───────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("TRAINING: Classical SVM (RBF Kernel)")
    logger.info("=" * 60)

    csvm = ClassicalSVM()
    csvm.fit(X_train, y_train, grid_search=True)
    csvm_metrics = csvm.evaluate(X_val, y_val)
    csvm_metrics["_y_test"] = y_val.tolist()

    csvm.save(os.path.join(results_dir, "classical_svm.joblib"))
    all_metrics.append(csvm_metrics)

    # ── 4. XGBoost ─────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("TRAINING: XGBoost")
    logger.info("=" * 60)

    try:
        xgb_clf = XGBoostClassifier()
        xgb_clf.fit(X_train, y_train, grid_search=True)
        xgb_metrics = xgb_clf.evaluate(X_val, y_val)
        xgb_metrics["_y_test"] = y_val.tolist()

        xgb_clf.save(os.path.join(results_dir, "xgboost.joblib"))
        all_metrics.append(xgb_metrics)
    except ImportError:
        logger.warning("XGBoost not available — skipping.")
        # Add placeholder metrics
        all_metrics.append({
            "model": "XGBoost",
            "accuracy": 0, "precision": 0, "recall": 0, "f1": 0,
            "auc_roc": None, "confusion_matrix": [[0, 0], [0, 0]],
            "training_time_s": 0, "inference_time_s": 0,
            "probabilities": [], "_y_test": [],
        })

    # ── Generate Reports ───────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("GENERATING REPORTS")
    logger.info("=" * 60)

    generate_comparison_table(all_metrics, results_dir)
    plot_roc_curves(all_metrics, results_dir)
    plot_confusion_matrices(all_metrics, results_dir)

    # Save full metrics as JSON
    json_path = os.path.join(results_dir, "all_metrics.json")
    # Remove _y_test (internal) before saving
    save_metrics = []
    for m in all_metrics:
        m_copy = {k: v for k, v in m.items() if not k.startswith("_")}
        save_metrics.append(m_copy)

    with open(json_path, "w") as f:
        json.dump(save_metrics, f, indent=2, default=str)
    logger.info(f"Full metrics saved to {json_path}")

    logger.info("Benchmark complete. All results in: " + results_dir)

    return all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run quantum vs classical benchmark")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    args = parser.parse_args()
    run_benchmark(args.config)
