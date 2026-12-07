"""Siamese CNN mimarisi (MobileNetV2 Transfer Learning + Projection Head + Contrastive Loss)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

from src.config import EMBEDDING_DIM, IMAGE_SIZE


def get_inference_transform() -> transforms.Compose:
    """Doğrulama, test ve canlı çıkarım için standart görüntü dönüşümü."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def get_train_transform() -> transforms.Compose:
    """Eğitim sırasında genelleme gücünü artıran hafif veri artırma dönüşümü."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE + 16, IMAGE_SIZE + 16)),
            transforms.RandomCrop((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class SiameseCNN(nn.Module):
    """
    Görsel benzerlik için Siamese CNN modeli.
    - Backbone: ImageNet üzerinde önceden eğitilmiş MobileNetV2 (son katmanlar fine-tune edilir).
    - Projection Head: 1280 -> 256 -> EMBEDDING_DIM (128), L2 normalize edilmiş özellik vektörü üretir.
    """

    def __init__(self, embedding_dim: int = EMBEDDING_DIM, pretrained: bool = True):
        super().__init__()
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)

        # İlk katmanları dondur, son 4 evrişim bloğunu fine-tuning için açık bırak
        for param in backbone.features[:-4].parameters():
            param.requires_grad = False

        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projection = nn.Sequential(
            nn.Linear(1280, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, embedding_dim),
        )

    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        """Tek bir ekran görüntüsünden L2-normalize embedding vektörü çıkarır."""
        feat = self.features(x)
        feat = self.pool(feat).flatten(1)
        emb = self.projection(feat)
        return F.normalize(emb, p=2, dim=1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """İki ekran görüntüsünün embedding vektörlerini paralel olarak hesaplar."""
        return self.forward_once(x1), self.forward_once(x2)


class CosineContrastiveLoss(nn.Module):
    """
    Siamese ağ için Kosinüs tabanlı Contrastive Loss:
    - label = 1 (aynı marka / benzer sayfalar): (1 - cos_sim)^2 minimize edilir -> cos_sim -> 1.0
    - label = 0 (farklı markalar / benzemez): max(0, cos_sim - margin)^2 minimize edilir -> cos_sim <= margin
    """

    def __init__(self, margin: float = 0.25):
        super().__init__()
        self.margin = margin

    def forward(self, emb1: torch.Tensor, emb2: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        cos_sim = F.cosine_similarity(emb1, emb2)
        pos_loss = label * torch.pow(1.0 - cos_sim, 2)
        neg_loss = (1.0 - label) * torch.pow(torch.clamp(cos_sim - self.margin, min=0.0), 2)
        return torch.mean(pos_loss + neg_loss)
