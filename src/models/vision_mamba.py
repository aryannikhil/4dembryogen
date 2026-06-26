import torch
import torch.nn as nn
try:
    from mamba_ssm import Mamba
except ImportError:
    class Mamba(nn.Module):
        def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
            super().__init__()
            self.proj = nn.Linear(d_model, d_model)
        def forward(self, x):
            return self.proj(x)

class VolumetricPatchEmbedding(nn.Module):
    def __init__(self, in_channels=7, patch_size=16, embed_dim=192):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        return self.norm(x.flatten(2).transpose(1, 2))

class EmbryoVisionMamba(nn.Module):
    def __init__(self, num_classes=17, embed_dim=192, depth=12):
        super().__init__()
        self.structure_embed = VolumetricPatchEmbedding(in_channels=7, embed_dim=embed_dim)
        self.motion_embed = nn.Conv2d(2, embed_dim, kernel_size=16, stride=16)
        
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "mamba": Mamba(d_model=embed_dim, d_state=16, d_conv=4, expand=2),
                "norm": nn.LayerNorm(embed_dim)
            }) for _ in range(depth)
        ])
        
        self.head = nn.Linear(embed_dim, num_classes)
        self.norm_final = nn.LayerNorm(embed_dim)

    def forward(self, volumetric_stack, motion_map):
        s = self.structure_embed(volumetric_stack)
        m = self.motion_embed(motion_map).flatten(2).transpose(1, 2)
        
        x = s + m # Additive Fusion
        
        for layer in self.layers:
            x = x + layer["mamba"](layer["norm"](x))
            
        return self.head(self.norm_final(x.mean(dim=1)))