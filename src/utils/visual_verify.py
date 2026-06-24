import h5py
import numpy as np
import matplotlib.pyplot as plt
import random
import os

# =======================
# CONFIGURATION
# =======================
HDF5_PATH = "/mnt/d/embryogen4d/data/processed/embryo_volumetric_v3.h5"
OUTPUT_DIR = "verification_samples"

def verify_quality(num_samples=10):
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    with h5py.File(HDF5_PATH, 'r') as h5f:
        images = h5f["images"]
        stages = h5f["stage"]
        ids = h5f["embryo_id"]
        times = h5f["time"]
        total = images.shape[0]

        print(f"Total frames available: {total}")
        print(f"Extracting {num_samples} random samples for audit...")

        planes = ['F-45', 'F-30', 'F-15', 'F0', 'F15', 'F30', 'F45']
        
        for s in range(num_samples):
            # Pick random index
            idx = random.randint(0, total - 1)
            
            stack = images[idx] # (7, 224, 224)
            eid = ids[idx].decode('utf-8')
            stage = stages[idx].decode('utf-8')
            time_val = times[idx]

            # Calculate Health Score (How many planes are NOT black)
            non_zero_planes = sum([1 for i in range(7) if np.count_nonzero(stack[i]) > 0])
            health_pct = (non_zero_planes / 7) * 100

            print(f"[{s+1}/{num_samples}] ID: {eid} | Stage: {stage} | Health: {health_pct:.1f}%")

            fig, axes = plt.subplots(1, 7, figsize=(25, 4))
            fig.suptitle(f"Sample {idx}: Embryo {eid} | Stage: {stage} | Time: {time_val:.1f}h", fontsize=14)
            
            for i in range(7):
                axes[i].imshow(stack[i], cmap='gray')
                axes[i].set_title(f"{planes[i]} {'(EMPTY)' if np.count_nonzero(stack[i])==0 else ''}")
                axes[i].axis('off')
            
            plt.tight_layout()
            plt.savefig(f"{OUTPUT_DIR}/sample_idx_{idx}.png")
            plt.close()

    print(f"\nAudit complete. Please check the '{OUTPUT_DIR}' folder.")

if __name__ == "__main__":
    verify_quality(10)