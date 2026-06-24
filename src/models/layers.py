import torch
import torch.nn as nn

class VolumetricPatchEmbedding(nn.Module):
    """
    Turns a 7-plane volumetric stack into a sequence of patches.
    Input: (Batch, 7, 224, 224)
    Output: (Batch, 196, 192) -> 196 patches of 192-dim features
    """
    def __init__(self, in_channels=7, patch_size=16, embed_dim=192):
        super().__init__()
        # Convolutional projection: Kernel size matches patch size
        self.proj = nn.Conv2d(
            in_channels, 
            embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: (B, 7, 224, 224)
        x = self.proj(x)                  # (B, embed_dim, 14, 14)
        x = x.flatten(2).transpose(1, 2)  # (B, 196, embed_dim)
        x = self.norm(x)
        return x

class MotionEmbedding(nn.Module):
    """
    Processes the 2-channel Optical Flow velocity maps.
    Input: (Batch, 2, 224, 224)
    """
    def __init__(self, in_channels=2, patch_size=16, embed_dim=192):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x