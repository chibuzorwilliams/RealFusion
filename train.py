#!/usr/bin/env python3
"""
RealFusion Training Script
Trains dual-encoder (ResNet-18 + CLIP) model for deepfake detection.

Usage:
    python train.py
    
    Or in Jupyter:
    %run train.py
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm.auto import tqdm
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import matplotlib.pyplot as plt
import warnings
import os

warnings.filterwarnings('ignore')

# Add src to path
src_path = Path(__file__).parent / 'src'
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from model import RealFusionModel
from dataset import RealFusionDataset


# =============================================================================
# Configuration
# =============================================================================

def get_device():
    """Auto-detect best available device."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f" Using CUDA: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print(" Using Apple Silicon (MPS)")
    else:
        device = torch.device('cpu')
        print(" Using CPU (training will be slow)")
    return device


CONFIG = {
    # Data
    'DATA_DIR': './data',
    'CSV_FILE': './data/train.csv',
    'VAL_SPLIT': 0.2,
    
    # Training
    'BATCH_SIZE': 32,
    'EPOCHS': 10,
    'LR': 1e-4,
    'WEIGHT_DECAY': 1e-5,
    'GRAD_CLIP': 1.0,
    
    # Checkpointing
    'CHECKPOINT_DIR': './checkpoints',
    'SAVE_EVERY_N_EPOCHS': 5,
}


# =============================================================================
# Data Loading
# =============================================================================

def get_transforms():
    """Get train and validation transforms."""
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    return train_transform, val_transform


def load_data(config):
    """Load and split dataset."""
    train_transform, val_transform = get_transforms()
    
    # Validate paths
    data_dir = Path(config['DATA_DIR'])
    csv_file = Path(config['CSV_FILE'])
    
    assert data_dir.exists(), f"Data directory not found: {data_dir}"
    assert csv_file.exists(), f"CSV file not found: {csv_file}"
    
    print("Loading dataset...")
    full_dataset = RealFusionDataset(
        csv_file=str(csv_file),
        root_dir=str(data_dir),
        transform=None,
        validate_on_init=False
    )
    
    print(full_dataset)
    
    # Train/Val split
    val_size = int(len(full_dataset) * config['VAL_SPLIT'])
    train_size = len(full_dataset) - val_size
    
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Apply transforms
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform
    
    print(f"\n Train samples: {len(train_dataset)}")
    print(f" Val samples: {len(val_dataset)}")
    
    return train_dataset, val_dataset


def get_dataloaders(train_dataset, val_dataset, config, device):
    """Create DataLoaders."""
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['BATCH_SIZE'],
        shuffle=True,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['BATCH_SIZE'] * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    print(f" Train batches: {len(train_loader)}")
    print(f" Val batches: {len(val_loader)}")
    
    return train_loader, val_loader


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    for img, clip_img, label in tqdm(dataloader, desc="Validating", leave=False):
        img = img.to(device)
        clip_img = clip_img.to(device)
        label = label.to(device)
        
        logits = model(img, clip_img)
        loss = criterion(logits, label)
        
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(label.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary', zero_division=0
    )
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'predictions': all_preds,
        'labels': all_labels
    }


# =============================================================================
# Checkpointing
# =============================================================================

def save_checkpoint(model, optimizer, epoch, metrics, checkpoint_dir, config, is_best=False):
    """Save model checkpoint."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'config': config
    }
    
    # Save last checkpoint
    torch.save(checkpoint, checkpoint_dir / 'last.pth')
    
    # Save best checkpoint
    if is_best:
        torch.save(checkpoint, checkpoint_dir / 'best.pth')
        print(f"  New best model saved (F1: {metrics['f1']:.4f})")
    
    # Periodic saves
    if (epoch + 1) % config['SAVE_EVERY_N_EPOCHS'] == 0:
        torch.save(checkpoint, checkpoint_dir / f'epoch_{epoch+1}.pth')


# =============================================================================
# Visualization
# =============================================================================

def plot_training_history(history, save_path):
    """Plot training curves."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss')
    axes[0, 0].plot(history['val_loss'], label='Val Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Accuracy
    axes[0, 1].plot(history['val_accuracy'], label='Val Accuracy', color='green')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # F1 Score
    axes[1, 0].plot(history['val_f1'], label='Val F1', color='orange')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1 Score')
    axes[1, 0].set_title('Validation F1 Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Learning Rate
    axes[1, 1].plot(history['learning_rate'], label='Learning Rate', color='red')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_title('Learning Rate Schedule')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f" Training curves saved to: {save_path}")


# =============================================================================
# Training Loop
# =============================================================================

def train(config=None):
    """Main training function."""
    if config is None:
        config = CONFIG
    
    # Setup
    device = get_device()
    checkpoint_dir = Path(config['CHECKPOINT_DIR'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Data
    train_dataset, val_dataset = load_data(config)
    train_loader, val_loader = get_dataloaders(train_dataset, val_dataset, config, device)
    
    # Model
    print("\nInitializing model...")
    model = RealFusionModel(dropout=0.3, freeze_clip=True, pretrained_resnet=True)
    model = model.to(device)
    print(model)
    
    # Optimizer (only trainable parameters)
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.AdamW(
        trainable_params,
        lr=config['LR'],
        weight_decay=config['WEIGHT_DECAY']
    )
    
    # Loss and scheduler
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config['EPOCHS'], eta_min=1e-6
    )
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_f1': [],
        'learning_rate': []
    }
    
    best_val_f1 = 0.0
    
    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)
    
    for epoch in range(config['EPOCHS']):
        # Training phase
        model.train()
        epoch_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{config['EPOCHS']}]", leave=True)
        
        for batch_idx, (img, clip_img, label) in enumerate(pbar):
            img = img.to(device)
            clip_img = clip_img.to(device)
            label = label.to(device)
            
            optimizer.zero_grad()
            logits = model(img, clip_img)
            loss = criterion(logits, label)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['GRAD_CLIP'])
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{scheduler.get_last_lr()[0]:.6f}"
            })
        
        # Validation phase
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        
        # Track history
        avg_train_loss = epoch_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(val_metrics['loss'])
        history['val_accuracy'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1'])
        history['learning_rate'].append(scheduler.get_last_lr()[0])
        
        # Print results
        print(f"\nEpoch [{epoch+1}/{config['EPOCHS']}] Results:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss:   {val_metrics['loss']:.4f}")
        print(f"  Val Acc:    {val_metrics['accuracy']:.4f}")
        print(f"  Val Prec:   {val_metrics['precision']:.4f}")
        print(f"  Val Recall: {val_metrics['recall']:.4f}")
        print(f"  Val F1:     {val_metrics['f1']:.4f}")
        print(f"  LR:         {scheduler.get_last_lr()[0]:.6f}")
        
        # Save checkpoint
        is_best = val_metrics['f1'] > best_val_f1
        if is_best:
            best_val_f1 = val_metrics['f1']
        
        save_checkpoint(model, optimizer, epoch, val_metrics, checkpoint_dir, config, is_best)
        print("-" * 60)
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best Validation F1: {best_val_f1:.4f}")
    print(f"Checkpoints saved to: {checkpoint_dir}")
    
    # Plot training curves
    plot_training_history(history, 'results/training_curves.png')
    
    return model, history


# =============================================================================
# Test Set Evaluation
# =============================================================================

def evaluate_test_set(model, config, device):
    """Evaluate on held-out test set."""
    _, val_transform = get_transforms()
    
    test_dataset = RealFusionDataset(
        csv_file='./data/test.csv',
        root_dir='./data',
        transform=val_transform
    )
    
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    
    test_metrics = evaluate(model, test_loader, criterion, device)
    
    print("\n" + "=" * 60)
    print("TEST SET RESULTS")
    print("=" * 60)
    print(f"Test Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"Test F1:        {test_metrics['f1']:.4f}")
    print(f"Test Precision: {test_metrics['precision']:.4f}")
    print(f"Test Recall:    {test_metrics['recall']:.4f}")
    
    return test_metrics


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    model, history = train()
    
    # Evaluate on test set
    device = get_device()
    test_metrics = evaluate_test_set(model, CONFIG, device)
