import torch
import torch.nn as nn
import torch.nn.functional as F

def Conv1d_with_init(in_channels, out_channels, kernel_size):
    layer = nn.Conv1d(in_channels, out_channels, kernel_size)
    nn.init.kaiming_normal_(layer.weight)
    return layer

def get_torch_trans(heads=8, layers=1, channels=64):
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=channels, nhead=heads, dim_feedforward=64, activation="gelu"
    )
    return nn.TransformerEncoder(encoder_layer, num_layers=layers)


class DiffusionEmbedding(nn.Module):
    def __init__(self, num_steps, embedding_dim=128, projection_dim=None):
        super().__init__()
        if projection_dim is None:
            projection_dim = embedding_dim
        self.register_buffer(
            "embedding",
            self._build_embedding(num_steps, embedding_dim / 2),
            persistent=False,
        )
        self.projection1 = nn.Linear(embedding_dim, projection_dim)
        self.projection2 = nn.Linear(projection_dim, projection_dim)

    def forward(self, diffusion_step):
        x = self.embedding[diffusion_step]
        x = self.projection1(x)
        x = F.silu(x)
        x = self.projection2(x)
        x = F.silu(x)
        return x

    def _build_embedding(self, num_steps, dim=64):
        steps = torch.arange(num_steps).unsqueeze(1)  # (T,1)
        frequencies = 10.0 ** (torch.arange(dim) / (dim - 1) * 4.0).unsqueeze(0)  # (1,dim)
        table = steps * frequencies  # (T,dim)
        table = torch.cat([torch.sin(table), torch.cos(table)], dim=1)  # (T,dim*2)
        return table
    
class DiffusionGraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, diffusion_steps=2, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.diffusion_steps = diffusion_steps
        # MLP that mixes the concatenated diffusion results
        input_dim = in_channels * (2 * diffusion_steps + 1)
        self.mlp = nn.Conv2d(input_dim, out_channels, kernel_size=(1, 1), bias=bias)

    def forward(self, x, base_shape, supports):
        B, C, NL = x.shape
        N, L = base_shape[2], base_shape[3]
        x = x.view(B, C, N, L)  # reshape into (B, C, N, L)

        # Start with the original signal (step 0)
        diffusion_results = [x]

        # Perform diffusion for each support (e.g., forward/backward adjacency)
        for support in supports:
            support = support.to(x.device)
            diffused = x
            for k in range(1, self.diffusion_steps + 1):
                diffused = torch.einsum("ij,bcjl->bcil", support, diffused)  # (B, C, N, L)
                diffusion_results.append(diffused)

        # Concatenate all diffusion results along channel dimension
        x_cat = torch.cat(diffusion_results, dim=1)  # (B, C*(2*steps+1), N, L)

        # Apply MLP (1x1 conv)
        out = self.mlp(x_cat)  # (B, out_channels, N, L)

        # Flatten temporal and node dimensions back
        return out.view(B, self.out_channels, N * L)