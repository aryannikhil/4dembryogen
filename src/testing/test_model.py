import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# Add the project root to sys.path so it can find 'src'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

# Internal Imports
from src.models.dataset import EmbryoDataset
from src.models.vision_mamba import EmbryoVisionMamba

def evaluate():
    # 1. Configuration - Matching your D: drive paths
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h5_path = "/mnt/d/embryogen4d/data/processed/embryo_volumetric_v3.h5"
    test_csv = "/mnt/d/embryogen4d/data/processed/split_test.csv"
    checkpoint_path = "/mnt/d/embryogen4d/models/checkpoints/best_model.pth"
    
    # 2. Dataset Initialization
    test_ds = EmbryoDataset(h5_path, test_csv)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
    
    # 3. Model Loading
    # Ensure num_classes matches your training (17)
    model = EmbryoVisionMamba(num_classes=17).to(device)
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    model.load_state_dict(torch.load(checkpoint_path))
    model.eval()
    
    all_preds = []
    all_labels = []

    print(f"--- Starting Final Evaluation on {len(test_ds)} frames ---")
    
    # 4. Inference Loop
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing Inference"):
            vols = batch["volumetric_stack"].to(device)
            motion = batch["motion_map"].to(device)
            labels = batch["label"].to(device)

            # Use Mixed Precision for faster testing
            with torch.amp.autocast('cuda'):
                outputs = model(vols, motion)
            
            _, preds = outputs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 5. Generate Comprehensive Report
    print("\n" + "="*30)
    print("EMBRYOGEN-AI TEST RESULTS")
    print("="*30)
    
    report = classification_report(
        all_labels, 
        all_preds, 
        target_names=test_ds.stages, 
        digits=4,
        labels=range(len(test_ds.stages))
    )
    print(report)

    # 6. Save Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(14, 11))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=test_ds.stages, yticklabels=test_ds.stages, cmap='mako')
    plt.xlabel('Predicted Biological Stage')
    plt.ylabel('True Biological Stage')
    plt.title('Embryo Development Confusion Matrix (Mamba Backbone)')
    
    # Save results to the project root for easy access
    output_path = "test_results_summary.png"
    plt.savefig(output_path)
    print(f"\n[SUCCESS] Confusion Matrix saved to: {os.path.abspath(output_path)}")

if __name__ == "__main__":
    evaluate()