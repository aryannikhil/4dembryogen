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
> Ensure that the paths in `config.yaml` and `backend/inference.py` match your local directory structure. The current configuration defaults to `/mnt/d/embryogen4d/`.

---

## Project Structure

- `backend/`: FastAPI application, preprocessing, and inference logic.
- `frontend/`: React source code and UI components.
- `models/`: Model architecture (`src/models`) and saved checkpoints.
- `src/`: Core training logic and data loaders.
- `config.yaml`: Global configuration for training and data paths.