import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import scipy.sparse as sp
import numpy as np

from models.adj import compute_support_gwn
from models.layers import Conv1d_with_init, get_torch_trans, DiffusionEmbedding


class diff_CAPRI(nn.Module):
    """Diffusion model with graph and temporal structure."""

    def __init__(self, config, inputdim=2, adj=None):
        super().__init__()
        self.channels = config["channels"]
        self.device = config["device"]
        self.adj = adj
        self.support = compute_support_gwn(self.adj, self.device)

        # Diffusion embedding for time steps
        self.diffusion_embedding = DiffusionEmbedding(
            num_steps=config["num_steps"],
            embedding_dim=config["diffusion_embedding_dim"],
        )

        # Input/output projections
        self.input_projection = Conv1d_with_init(inputdim, self.channels, 1)
        self.output_projection1 = Conv1d_with_init(self.channels, self.channels, 1)
        self.output_projection2 = Conv1d_with_init(self.channels, 1, 1)
        nn.init.zeros_(self.output_projection2.weight)

        # Residual layers
        self.residual_layers = nn.ModuleList(
            [
                ResidualBlock(
                    side_dim=config["side_dim"],
                    channels=self.channels,
                    diffusion_embedding_dim=config["diffusion_embedding_dim"],
                    nheads=config["nheads"],
                )
                for _ in range(config["layers"])
            ]
        )

    def forward(self, x, cond_info, diffusion_step, graph_layers):
        """
        Forward pass for the diffusion model.

        Args:
            x (Tensor): Input tensor of shape (B, inputdim, K, L).
            cond_info (Tensor): Conditioning information.
            diffusion_step (Tensor): Diffusion step indices (B,).
            graph_layers (list): Graph convolution layers.

        Returns:
            Tensor: Predicted noise of shape (B, K, L).
            List[Tensor]: Hidden states from residual layers.
        """
        B, inputdim, K, L = x.shape

        # Input projection
        x = x.reshape(B, inputdim, K * L)
        x = F.relu(self.input_projection(x))
        x = x.reshape(B, self.channels, K, L)

        diffusion_emb = self.diffusion_embedding(diffusion_step)

        # Residual layers
        skip_connections, hidden_states = [], []
        for i, layer in enumerate(self.residual_layers):
            graph_layer = graph_layers[i]
            x, skip, h = layer(x, cond_info, diffusion_emb, self.support, graph_layer)
            skip_connections.append(skip)
            hidden_states.append(h)

        # Aggregate skip connections
        x = torch.sum(torch.stack(skip_connections), dim=0) / math.sqrt(len(self.residual_layers))

        # Output projection
        x = x.reshape(B, self.channels, K * L)
        x = F.relu(self.output_projection1(x))
        x = self.output_projection2(x)
        x = x.reshape(B, K, L)

        return x, hidden_states


class ResidualBlock(nn.Module):
    def __init__(self, side_dim, channels, diffusion_embedding_dim, nheads):
        super().__init__()
        self.diffusion_projection = nn.Linear(diffusion_embedding_dim, channels)
        self.cond_projection = Conv1d_with_init(side_dim, 2 * channels, 1)
        self.mid_projection = Conv1d_with_init(channels, 2 * channels, 1)
        self.output_projection = Conv1d_with_init(channels, 2 * channels, 1)

        self.time_layer = get_torch_trans(heads=nheads, layers=1, channels=channels)

    def forward_time(self, y, base_shape):
        """Apply temporal transformer along L dimension."""
        B, channel, K, L = base_shape
        if L == 1:
            return y

        y = y.reshape(B, channel, K, L).permute(0, 2, 1, 3)  # (B,K,channel,L)
        y = y.reshape(B * K, channel, L)

        # Temporal transformer
        y = self.time_layer(y.permute(2, 0, 1))               # (L, B*K, channel)
        y = y.permute(1, 2, 0).reshape(B, K, channel, L)
        y = y.permute(0, 2, 1, 3).reshape(B, channel, K * L)

        return y

    def forward(self, x, cond_info, diffusion_emb, support, graph_layer):
        B, channel, K, L = x.shape
        base_shape = x.shape
        x = x.reshape(B, channel, K * L)

        # Add diffusion embedding
        diffusion_emb = self.diffusion_projection(diffusion_emb).unsqueeze(-1)
        y = x + diffusion_emb

        # Graph + temporal layers
        y_spa = graph_layer(y, base_shape, support)
        y_time = self.forward_time(y_spa, base_shape)

        # Mid-projection
        y = self.mid_projection(y_time)

        # Conditioning
        _, cond_dim, _, _ = cond_info.shape
        cond_info = cond_info.reshape(B, cond_dim, K * L)
        cond_info = self.cond_projection(cond_info)
        y = y + cond_info

        # Gated activation
        gate, filt = torch.chunk(y, 2, dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filt)
        y = self.output_projection(y)

        # Residual + skip
        residual, skip = torch.chunk(y, 2, dim=1)
        residual = residual.reshape(base_shape)
        skip = skip.reshape(base_shape)
        x = x.reshape(base_shape)

        return (x + residual) / math.sqrt(2.0), skip, y_time.reshape(base_shape)
    

