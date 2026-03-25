"""
RealFusion: Dual-Encoder Deepfake Detection

A hybrid deep learning approach combining ResNet-18 and CLIP
for detecting AI-manipulated images.
"""

from .model import RealFusionModel, create_realfusion_model
from .dataset import RealFusionDataset

__all__ = [
    'RealFusionModel',
    'RealFusionDataset', 
    'create_realfusion_model'
]

__version__ = '1.0.0'
