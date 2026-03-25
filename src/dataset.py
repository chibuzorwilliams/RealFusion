"""
RealFusion Dataset Module
Handles loading and preprocessing of deepfake detection images for dual ResNet+CLIP architecture.

CSV Format:
    Image,Caption,Manipulation Type,...,Label
    - Label: 0 = Real, 1 = Fake
    
Folder Structure:
    data/
    ├── Train/Original/      (real images)
    ├── Train/Manipulated/   (fake images)
    ├── Test/Original/
    └── Test/Manipulated/
"""

import os
from pathlib import Path
from typing import Optional, Tuple, Callable, Dict

import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from transformers import CLIPProcessor


class RealFusionDataset(Dataset):
    """
    Dataset for RealFusion deepfake detection.
    
    Handles dual preprocessing for ResNet-18 and CLIP encoders.
    
    Args:
        csv_file: Path to CSV with columns ['Image', 'Label']
                  Label: 0=Real, 1=Fake
        root_dir: Root directory containing image folders
        transform: Optional transforms for ResNet preprocessing
                   (CLIP has its own processor)
        validate_on_init: If True, verify all images exist at startup
                          (slower but catches missing files early)
    """
    
    def __init__(
        self, 
        csv_file: str, 
        root_dir: str, 
        transform: Optional[Callable] = None,
        validate_on_init: bool = False
    ):
        self.root_dir = Path(root_dir)
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Root directory not found: {root_dir}")
        
        # Load and validate CSV
        self.annotations = pd.read_csv(csv_file)
        self._validate_csv()
        
        self.transform = transform
        
        # Initialize CLIP processor
        self.clip_processor = CLIPProcessor.from_pretrained(
            "openai/clip-vit-large-patch14"
        )
        
        # Optional: Build path cache for faster loading
        self._image_paths: Dict[int, Path] = {}
        if validate_on_init:
            print("Building image path cache (this may take a minute)...")
            self._build_path_cache()
            print(f"Cache built: {len(self._image_paths)} valid images")

    def _validate_csv(self) -> None:
        """Validate CSV has required columns and valid labels."""
        required_cols = {"Image", "Label"}
        if not required_cols.issubset(self.annotations.columns):
            raise ValueError(
                f"CSV must contain columns: {required_cols}\n"
                f"Found: {self.annotations.columns.tolist()}"
            )
        
        # Check for invalid labels
        unique_labels = self.annotations['Label'].unique()
        invalid_labels = [l for l in unique_labels if l not in [0, 1]]
        if invalid_labels:
            raise ValueError(
                f"Found invalid labels: {invalid_labels}\n"
                f"Labels must be 0 (Real) or 1 (Fake)"
            )
    
    def _build_path_cache(self) -> None:
        """
        Pre-compute all image paths to avoid repeated filesystem checks.
        Makes dataset loading ~100x faster after initial cache build.
        """
        search_patterns = [
            "",  
            "Train/Original",
            "Train/Manipulated", 
            "Test/Original",
            "Test/Manipulated",
            "train/Original", 
            "train/Manipulated",
            "test/Original",
            "test/Manipulated",
            "Train",
            "Test",
            "train",
            "test"
        ]
        
        missing_images = []
        for idx, row in self.annotations.iterrows():
            img_id = row["Image"]
            found = False
            
            for pattern in search_patterns:
                candidate = self.root_dir / pattern / img_id
                if candidate.exists():
                    self._image_paths[idx] = candidate
                    found = True
                    break
            
            if not found:
                missing_images.append(img_id)
        
        if missing_images:
            print(f"⚠️  Warning: {len(missing_images)} images not found")
            print(f"First 5 missing: {missing_images[:5]}")

    def _find_image_path(self, img_id: str) -> Path:
        """
        Find image file in various possible subdirectories.
        
        Args:
            img_id: Image filename (e.g., 'COCO_DF_xxx.jpg')
            
        Returns:
            Full path to image file
            
        Raises:
            FileNotFoundError: If image cannot be found
        """
        # Try root directory first
        img_path = self.root_dir / img_id
        if img_path.exists():
            return img_path
        
        # Check common subdirectories
        search_patterns = [
            "Train/Original",
            "Train/Manipulated",
            "Test/Original",
            "Test/Manipulated",
            "train/Original",
            "train/Manipulated",
            "test/Original",
            "test/Manipulated",
            "Train",
            "Test",
            "train",
            "test"
        ]
        
        for pattern in search_patterns:
            candidate = self.root_dir / pattern / img_id
            if candidate.exists():
                return candidate
        
        # Image not found in any location
        raise FileNotFoundError(
            f"Image not found: {img_id}\n"
            f"Searched in: {self.root_dir} and subdirectories\n"
            f"Hint: Check that images are in Train/Test subfolders"
        )

    def __len__(self) -> int:
        """Return total number of samples in dataset."""
        return len(self.annotations)

    def __getitem__(
        self, 
        index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Load and preprocess a single sample.
        
        Args:
            index: Sample index
            
        Returns:
            Tuple of (resnet_tensor, clip_tensor, label):
                resnet_tensor: Preprocessed for ResNet (3, 224, 224)
                clip_tensor: Preprocessed for CLIP (3, 224, 224)
                label: 0 (Real) or 1 (Fake)
                
        Raises:
            FileNotFoundError: If image file doesn't exist
            RuntimeError: If image cannot be loaded
        """
        # Get image metadata
        row = self.annotations.iloc[index]
        img_id = row["Image"]
        label = int(row["Label"])
        
        # Validate label
        if label not in [0, 1]:
            raise ValueError(
                f"Invalid label {label} for image {img_id}. "
                f"Expected 0 (Real) or 1 (Fake)"
            )
        
        # Find image path (use cache if available)
        if index in self._image_paths:
            img_path = self._image_paths[index]
        else:
            img_path = self._find_image_path(img_id)
        
        # Load image
        try:
            image = Image.open(img_path).convert("RGB")
        except (IOError, OSError) as e:
            raise RuntimeError(
                f"Cannot open image {img_path}: {e}\n"
                f"Image may be corrupted or in unsupported format"
            )
        
        # Preprocessing Path 1: ResNet
        if self.transform:
            try:
                image_tensor = self.transform(image)
            except Exception as e:
                raise RuntimeError(
                    f"Transform failed for {img_path}: {e}"
                )
        else:
            # No transform provided - this will likely cause issues
            image_tensor = image
        
        # Preprocessing Path 2: CLIP
        try:
            clip_inputs = self.clip_processor(
                images=image, 
                return_tensors="pt"
            ).pixel_values.squeeze(0)
        except Exception as e:
            raise RuntimeError(
                f"CLIP preprocessing failed for {img_path}: {e}"
            )
        
        return image_tensor, clip_inputs, torch.tensor(label, dtype=torch.long)
    
    def get_class_distribution(self) -> Dict[str, any]:
        """
        Get distribution of classes in dataset.
        
        Returns:
            Dict with keys: 'real_count', 'fake_count', 'total', 'balance'
        """
        label_counts = self.annotations['Label'].value_counts()
        real_count = label_counts.get(0, 0)
        fake_count = label_counts.get(1, 0)
        total = len(self.annotations)
        
        return {
            'real_count': int(real_count),
            'fake_count': int(fake_count),
            'total': total,
            'balance': fake_count / total if total > 0 else 0.0
        }
    
    def __repr__(self) -> str:
        """String representation of dataset."""
        dist = self.get_class_distribution()
        return (
            f"RealFusionDataset(\n"
            f"  samples={dist['total']},\n"
            f"  real={dist['real_count']},\n"
            f"  fake={dist['fake_count']},\n"
            f"  balance={dist['balance']:.1%}\n"
            f")"
        )
