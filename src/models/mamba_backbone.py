import torch
import torch.nn as nn
from mamba_ssm import Mamba 

class EmbryoMambaEncoder(nn.Module):
    def __init__(self, embed_dim=192, depth=12, d_state=16):
        super().__init__()
        
        # Stack of 12 Mamba Layers
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "mamba": Mamba(
                    d_model=embed_dim, 
                    d_state=d_state, 
                    d_conv=4, 
                    expand=2
                ),
                "norm": nn.LayerNorm(embed_dim)
            })
            for _ in range(depth)
        ])
        
    def forward(self, x):
        for layer in self.layers:
            # Residual Connection: x = x + Mamba(Norm(x))
            x = x + layer["mamba"](layer["norm"](x))
        return x