import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Internal Imports
from src.models.dataset import EmbryoDataset
from src.models.vision_mamba import EmbryoVisionMamba

# Initialize GradScaler for 16-bit precision (Saves VRAM)
scaler = torch.amp.GradScaler('cuda')

def run_phase(model, loader, criterion, config, optimizer=None, phase="train"):
    device = torch.device(config['device'])
    is_train = phase == "train"
    model.train() if is_train else model.eval()
    
    total_loss, correct, total = 0, 0, 0
    pbar = tqdm(loader, desc=f"{phase.upper()}")

    with torch.set_grad_enabled(is_train):
        for batch in pbar:
            vols = batch["volumetric_stack"].to(device)
            motion = batch["motion_map"].to(device)
            labels = batch["label"].to(device)

            # Mixed Precision Forward Pass
            with torch.amp.autocast('cuda'):
                outputs = model(vols, motion)
                loss = criterion(outputs, labels)

            if is_train:
                optimizer.zero_grad()
                
                # Mixed Precision Backward Pass
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['train']['grad_clip'])
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item()
            _, pred = outputs.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()
            
            pbar.set_postfix(loss=f"{total_loss/len(loader):.4f}", acc=f"{100.*correct/total:.2f}%")

    return total_loss/len(loader), 100.*correct/total

def main(config):
    device = torch.device(config['device'])
    
    # Setup Directories
    os.makedirs(config['data']['checkpoint_dir'], exist_ok=True)
    writer = SummaryWriter(config['data']['log_dir'])

    # Dataset Initialization
    train_ds = EmbryoDataset(config['data']['h5_path'], config['data']['train_csv'])
    val_ds = EmbryoDataset(config['data']['h5_path'], config['data']['val_csv'])
    
    train_loader = DataLoader(
        train_ds, 
        batch_size=config['train']['batch_size'], 
        shuffle=True, 
        num_workers=config['train']['num_workers'], 
        pin_memory=config['train']['pin_memory']
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=config['train']['batch_size'], 
        shuffle=False, 
        num_workers=config['train']['num_workers'], 
        pin_memory=config['train']['pin_memory']
    )

    # Model Initialization
    model = EmbryoVisionMamba(num_classes=config['model']['num_classes']).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=config['train']['lr'], 
        weight_decay=config['train']['weight_decay']
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['train']['epochs'])

    best_val_loss = float('inf')

    for epoch in range(config['train']['epochs']):
        t_loss, t_acc = run_phase(model, train_loader, criterion, config, optimizer, "train")
        v_loss, v_acc = run_phase(model, val_loader, criterion, config, phase="val")
        
        # TensorBoard Logging
        writer.add_scalars("Loss", {"Train": t_loss, "Val": v_loss}, epoch)
        writer.add_scalars("Accuracy", {"Train": t_acc, "Val": v_acc}, epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]['lr'], epoch)

        # Save Best Model
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            checkpoint_path = os.path.join(config['data']['checkpoint_dir'], "best_model.pth")
            torch.save(model.state_dict(), checkpoint_path)
        
        scheduler.step()
    
    writer.close()

if __name__ == "__main__":
    # This block allows the script to still be run standalone if needed
    import yaml
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
        cfg['device'] = "cuda" if torch.cuda.is_available() else "cpu"
        cfg['train']['grad_clip'] = 1.0 # Default fallback
    main(cfg)