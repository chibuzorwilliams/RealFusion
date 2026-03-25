"""
RealFusion Model Architecture
Dual-encoder deepfake detection using ResNet-18 + CLIP ViT-Large.

Architecture Overview:
    ┌─────────────────────────────────────────────────────────────┐
    │                    Input Image (224×224×3)                  │
    └─────────────────────────────────────────────────────────────┘
                                   │
              ┌────────────────────┴────────────────────┐
              ▼                                         ▼
    ┌─────────────────────┐                 ┌─────────────────────┐
    │     ResNet-18       │                 │   CLIP ViT-L/14     │
    │   (Trainable)       │                 │     (Frozen)        │
    │  Texture/Artifacts  │                 │  Semantic Content   │
    └─────────────────────┘                 └─────────────────────┘
              │                                         │
              ▼                                         ▼
         512-dim                                   768-dim
              │                                         │
              └────────────────┬────────────────────────┘
                               ▼
                    ┌─────────────────────┐
                    │   Concatenate       │
                    │    (1280-dim)       │
                    └─────────────────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   Fusion Network    │
                    │  1280 → 512 → 2     │
                    │  (with dropout)     │
                    └─────────────────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   [real, fake]      │
                    │   Label 0    1      │
                    └─────────────────────┘

Training Strategy:
    - ResNet-18: Trainable (learns dataset-specific texture patterns)
    - CLIP: Frozen (preserves pre-trained semantic knowledge)
    - Fusion: Trainable (learns to combine both feature spaces)
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models
from transformers import CLIPModel


class RealFusionModel(nn.Module):
    """
    Dual-encoder model for deepfake detection.
    
    Combines ResNet-18 (texture/artifact detection) with CLIP ViT-Large
    (semantic understanding) for robust fake image classification.
    
    Args:
        fusion_hidden_dim: Hidden dimension for fusion network (default: 512)
        dropout: Dropout rate for fusion network (default: 0.3)
        freeze_clip: Whether to freeze CLIP weights (default: True)
        pretrained_resnet: Whether to use ImageNet pretrained ResNet (default: True)
        
    Output:
        Logits of shape (batch_size, 2) for [real, fake] classes
    """
    
    def __init__(
        self,
        fusion_hidden_dim: int = 512,
        dropout: float = 0.3,
        freeze_clip: bool = True,
        pretrained_resnet: bool = True
    ):
        super(RealFusionModel, self).__init__()
        
        self.fusion_hidden_dim = fusion_hidden_dim
        self.dropout_rate = dropout
        self.freeze_clip = freeze_clip
        
        # =====================================================================
        # Encoder 1: ResNet-18 (Texture/Artifact Detection)
        # =====================================================================
        # We remove the final classification layer to get raw features (512 dim)
        if pretrained_resnet:
            self.resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            self.resnet = models.resnet18(weights=None)
        
        # Replace classification head with identity to get features
        self.resnet.fc = nn.Identity()
        # ResNet-18 output: 512-dimensional feature vector
        
        # =====================================================================
        # Encoder 2: CLIP ViT-Large (Semantic Understanding)
        # =====================================================================
        # We freeze CLIP to preserve its pre-trained knowledge
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
        
        if freeze_clip:
            self.clip.requires_grad_(False)
            self.clip.eval()
        # CLIP ViT-Large output: 768-dimensional feature vector
        
        # =====================================================================
        # Fusion Network (Combines Both Feature Spaces)
        # =====================================================================
        # ResNet (512) + CLIP (768) = 1280 dimensions
        combined_dim = 512 + 768
        
        self.fusion = nn.Sequential(
            nn.Linear(combined_dim, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, 2)  # Output: [real, fake] logits
        )
        
    def forward(
        self, 
        resnet_input: torch.Tensor, 
        clip_input: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through dual encoders and fusion network.
        
        Args:
            resnet_input: Batch of images preprocessed for ResNet
                          Shape: (batch_size, 3, 224, 224)
            clip_input: Batch of images preprocessed for CLIP
                        Shape: (batch_size, 3, 224, 224)
                        
        Returns:
            Logits of shape (batch_size, 2) for [real, fake] classes
        """
        # Path 1: ResNet features (texture/artifacts)
        resnet_features = self.resnet(resnet_input)  # (batch, 512)
        
        # Path 2: CLIP features (semantic content)
        # We only need the image features, not text
        clip_outputs = self.clip.get_image_features(clip_input)  # (batch, 768)
        
        # Combine features
        combined = torch.cat([resnet_features, clip_outputs], dim=1)  # (batch, 1280)
        
        # Classification
        logits = self.fusion(combined)  # (batch, 2)
        
        return logits
    
    def get_trainable_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_parameters(self) -> int:
        """Count total parameters (including frozen)."""
        return sum(p.numel() for p in self.parameters())
    
    def get_parameter_breakdown(self) -> Dict[str, Dict[str, int]]:
        """
        Get detailed parameter counts by component.
        
        Returns:
            Dict with counts for each component (ResNet, CLIP, Fusion)
        """
        def count_params(module):
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            total = sum(p.numel() for p in module.parameters())
            return {'trainable': trainable, 'total': total}
        
        return {
            'resnet': count_params(self.resnet),
            'clip': count_params(self.clip),
            'fusion': count_params(self.fusion),
            'total': {
                'trainable': self.get_trainable_parameters(),
                'total': self.get_total_parameters()
            }
        }
    
    def freeze_resnet(self) -> None:
        """Freeze ResNet weights."""
        self.resnet.requires_grad_(False)
        
    def unfreeze_resnet(self) -> None:
        """Unfreeze ResNet weights."""
        self.resnet.requires_grad_(True)
    
    def freeze_clip(self) -> None:
        """Freeze CLIP weights."""
        self.clip.requires_grad_(False)
        self.clip.eval()
        
    def unfreeze_clip(self) -> None:
        """Unfreeze CLIP weights (use with caution)."""
        self.clip.requires_grad_(True)
        self.clip.train()
    
    def extract_features(
        self, 
        resnet_input: torch.Tensor, 
        clip_input: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract intermediate features for analysis/visualization.
        
        Args:
            resnet_input: Batch preprocessed for ResNet
            clip_input: Batch preprocessed for CLIP
            
        Returns:
            Tuple of (resnet_features, clip_features, combined_features)
        """
        resnet_features = self.resnet(resnet_input)
        clip_features = self.clip.get_image_features(clip_input)
        combined = torch.cat([resnet_features, clip_features], dim=1)
        return resnet_features, clip_features, combined
    
    def __repr__(self) -> str:
        """Clean string representation."""
        breakdown = self.get_parameter_breakdown()
        return (
            f"RealFusionModel(\n"
            f"  ResNet-18: {breakdown['resnet']['trainable']:,} trainable / "
            f"{breakdown['resnet']['total']:,} total\n"
            f"  CLIP ViT-L: {breakdown['clip']['trainable']:,} trainable / "
            f"{breakdown['clip']['total']:,} total\n"
            f"  Fusion: {breakdown['fusion']['trainable']:,} trainable / "
            f"{breakdown['fusion']['total']:,} total\n"
            f"  ──────────────────────────────────\n"
            f"  Total: {breakdown['total']['trainable']:,} trainable / "
            f"{breakdown['total']['total']:,} total\n"
            f")"
        )


def create_realfusion_model(
    device: Optional[str] = None,
    **kwargs
) -> RealFusionModel:
    """
    Factory function to create RealFusionModel with auto device detection.
    
    Args:
        device: Target device ('cuda', 'mps', 'cpu') or None for auto-detect
        **kwargs: Arguments passed to RealFusionModel
        
    Returns:
        RealFusionModel on specified device
    """
    if device is None:
        if torch.cuda.is_available():
            device = 'cuda'
        elif torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    
    model = RealFusionModel(**kwargs)
    model = model.to(device)
    
    print(f"Created RealFusionModel on device: {device}")
    print(model)
    
    return model
