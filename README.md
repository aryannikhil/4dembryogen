# EmbryoGen 4D

**4D AI for Automated Embryo Morphokinetic Analysis**

This project consists of a Vision Mamba-based inference engine (Backend) and a modern React-based dashboard (Frontend) for real-time embryo analysis.

---

## Getting Started

### 1. Prerequisites
- **Python 3.10+**
- **Node.js 18+** & **npm**
- **NVIDIA GPU** with CUDA 12.x (Recommended for Mamba inference)
- **WSL2** (Recommended for Windows users to maintain path compatibility)

---

## Backend Setup & Execution

The backend is built with **FastAPI** and uses a **Vision Mamba** backbone for 4D inference.

1. **Activate Virtual Environment**:
   ```bash
   # Linux/WSL
   source .venv4degen/bin/activate
   # Windows (Native)
   .\.venv4degen\Scripts\activate
   ```

2. **Start the API Server**:
   From the project root:
   ```bash
   uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
   ```
   - **API Endpoint**: `http://localhost:8000`
   - **Interactive Docs**: `http://localhost:8000/docs`

---

## Frontend Setup & Execution

The frontend is a **Vite + React** application.

1. **Navigate to Directory**:
   ```bash
   cd frontend/embryogen-front
   ```

2. **Install Dependencies**:
   ```bash
   npm install
   ```

3. **Run Development Server**:
   ```bash
   npm run dev
   ```
   - **URL**: `http://localhost:5173`

---

##  Model Training (Optional)

To retrain or run experiments using the `config.yaml` parameters:

```bash
python main.py --config config.yaml
```

> [!IMPORTANT]
> Ensure that the paths in `config.yaml` and `backend/inference.py` match your local directory structure. The default configuration is set to `D:/4dembryogen/`.

---

## Project Structure

- `backend/`: FastAPI application, preprocessing, and inference logic.
- `frontend/`: React source code and UI components.
- `models/`: Model architecture (`src/models`) and saved checkpoints.
- `src/`: Core training logic, data loaders, and quantum pipeline (`src/quantum/`).
- `quantum_results/`: Pre-computed embeddings (`embeddings.npz`), benchmark charts, and trained QML/classical models.
- `config.yaml`: Global configuration for training, paths, and quantum hyperparameters.

---

## 🔬 Quantum ML Synthetic Embeddings (`embeddings.npz`)

The synthetic dataset for the Quantum Machine Learning (QML) benchmarking pipeline is stored at **[`quantum_results/embeddings.npz`](file:///d:/4dembryogen/quantum_results/embeddings.npz)**. It consists of feature vectors extracted through the `EmbryoVisionMamba` backbone, reduced via PCA to match an 8-qubit quantum circuit, paired with synthetic clinical abnormality binary labels.

### Dataset Overview & Tensor Breakdown

| Array Key | Shape | Dtype | Range $[min, max]$ | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`X_train_raw`** | `(160, 192)` | `float32` | `[-4.16, 3.92]` | Raw 192-dimensional embeddings for the training set extracted from `EmbryoVisionMamba.norm_final`. |
| **`X_train_pca`** | `(160, 8)` | `float32` | `[-8.97, 10.05]` | 8-dimensional PCA-reduced training features used directly as quantum state inputs (8 qubits). |
| **`y_train`** | `(160,)` | `int64` | `{0, 1}` | Binary classification labels (Train: 136 Normal `0`, 24 Abnormal `1` ~15% imbalance). |
| **`X_val_raw`** | `(40, 192)` | `float32` | `[-3.47, 3.84]` | Raw 192-dimensional validation feature embeddings. |
| **`X_val_pca`** | `(40, 8)` | `float32` | `[-6.18, 6.23]` | 8-dimensional PCA-reduced validation features for model evaluation. |
| **`y_val`** | `(40,)` | `int64` | `{0, 1}` | Validation labels (Val: 34 Normal `0`, 6 Abnormal `1` ~15% imbalance). |
| **`pca_explained_variance`**| `(8,)` | `float32` | `[0.0319, 0.0497]` | Explained variance ratio for each of the 8 principal components (Total explained variance: **32.44%**). |

### Class Distribution

| Split | Normal (`0`) | Abnormal (`1`) | Total Samples | Imbalance Ratio |
| :--- | :--- | :--- | :--- | :--- |
| **Train** | 136 (85%) | 24 (15%) | 160 | 15.0% |
| **Validation** | 34 (85%) | 6 (15%) | 40 | 15.0% |
| **Total** | **170** | **30** | **200** | **15.0%** |

### PCA Explained Variance per Component

| Component | Explained Variance (%) | Cumulative Variance (%) |
| :---: | :---: | :---: |
| **PC 1** | 4.97% | 4.97% |
| **PC 2** | 4.85% | 9.82% |
| **PC 3** | 4.23% | 14.05% |
| **PC 4** | 3.95% | 18.00% |
| **PC 5** | 3.91% | 21.91% |
| **PC 6** | 3.74% | 25.65% |
| **PC 7** | 3.60% | 29.25% |
| **PC 8** | 3.19% | **32.44%** |

### Loading and Inspecting in Python

```python
import numpy as np

# Load the synthetic embeddings
data = np.load("quantum_results/embeddings.npz")

print("Keys:", data.files)
X_train_pca = data["X_train_pca"]  # Shape: (160, 8)
y_train     = data["y_train"]      # Shape: (160,)
X_val_pca   = data["X_val_pca"]    # Shape: (40, 8)
y_val       = data["y_val"]        # Shape: (40,)

print(f"Train features shape: {X_train_pca.shape}, Labels: {np.bincount(y_train)}")
print(f"Val features shape:   {X_val_pca.shape}, Labels: {np.bincount(y_val)}")
```

### Regenerating the Dataset

To re-run the synthetic feature extraction pipeline:
```bash
python -m src.quantum.generate_synthetic
```