import os
import yaml
import torch
import argparse
from src.models.vision_mamba import EmbryoVisionMamba
from src.training.train_engine import main as train_main

def load_config(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    # Ensure device is set in config for the engine to use
    config['device'] = "cuda" if torch.cuda.is_available() else "cpu"
    return config

def run_experiment(config_path):
    # 1. Load Configuration
    config = load_config(config_path)
    
    # 2. Environment Setup
    os.makedirs(config['data']['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['data']['log_dir'], exist_ok=True)
    
    device = torch.device(config['device'])
    print(f"System Check: Device set to {device}")
    
    if torch.cuda.is_available():
        # Corrected VRAM diagnostic call
        gpu_props = torch.cuda.get_device_properties(0)
        total_vram = gpu_props.total_memory / (1024 ** 2)
        print(f"Memory Check: {gpu_props.name} | Total VRAM: {total_vram:.2f} MB")

    # 3. Trigger Training Engine
    print("Starting Training Engine...")
    try:
        # We pass the loaded config dictionary to your updated train_engine.py
        train_main(config)
    except torch.cuda.OutOfMemoryError:
        print("\nERROR: Out of Memory (OOM) on GPU.")
        print("ACTION: Open config.yaml and reduce 'batch_size' (try 2 or 4).")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EmbryoGenAI Training Launcher")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    args = parser.parse_args()
    
    run_experiment(args.config)