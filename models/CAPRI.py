import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import networkx as nx

from models.diff_models import diff_CAPRI

class CAPRI_base(nn.Module):
    def __init__(self, target_dim, config, device, adj):
        super().__init__()
        self.device = device
        self.target_dim = target_dim
        self.adj = adj

        # Embedding dimensions
        self.emb_time_dim = config["model"]["timeemb"]
        self.emb_feature_dim = config["model"]["featureemb"]
        self.emb_total_dim = self.emb_time_dim + self.emb_feature_dim + 1  # +1 for conditional mask

        # Feature embedding
        self.embed_layer = nn.Embedding(
            num_embeddings=self.target_dim,
            embedding_dim=self.emb_feature_dim
        )

        # Diffusion model configuration
        config_diff = config["diffusion"]        
        config_diff["device"] = device
        config_diff["side_dim"] = self.emb_total_dim

        adj_tensor = torch.tensor(self.adj, dtype=torch.float32).to(self.device)
        input_dim = 2
        self.diffmodel = diff_CAPRI(config_diff, input_dim, adj_tensor)

        # Diffusion schedule
        self.num_steps = config_diff["num_steps"]
        if config_diff["schedule"] == "quad":
            self.beta = np.linspace(
                config_diff["beta_start"] ** 0.5, config_diff["beta_end"] ** 0.5, self.num_steps
            ) ** 2
        elif config_diff["schedule"] == "linear":
            self.beta = np.linspace(
                config_diff["beta_start"], config_diff["beta_end"], self.num_steps
            )

        self.alpha_hat = 1 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.alpha_torch = torch.tensor(self.alpha, dtype=torch.float32).to(self.device)
        self.alpha_torch = self.alpha_torch.unsqueeze(1).unsqueeze(1)

    def time_embedding(self, pos, d_model=128):
        """Sinusoidal time embedding."""
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model, device=self.device)
        position = pos.unsqueeze(2)
        div_term = 1 / torch.pow(
            10000.0,
            torch.arange(0, d_model, 2, device=self.device) / d_model
        )
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe

    def get_side_info(self, observed_tp, cond_mask):
        """Construct side information (time, feature, mask)."""
        B, K, L = cond_mask.shape

        # Time embedding
        time_embed = self.time_embedding(observed_tp, self.emb_time_dim)  # (B,L,emb)
        time_embed = time_embed.unsqueeze(2).expand(-1, -1, K, -1)        # (B,L,K,emb)

        # Feature embedding
        feature_embed = self.embed_layer(torch.arange(self.target_dim, device=self.device))
        feature_embed = feature_embed.unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)

        # Concatenate
        side_info = torch.cat([time_embed, feature_embed], dim=-1)  # (B,L,K,emb_total)
        side_info = side_info.permute(0, 3, 2, 1)                   # (B,emb_total,K,L)

        # Add conditional mask
        side_mask = cond_mask.unsqueeze(1)                          # (B,1,K,L)
        side_info = torch.cat([side_info, side_mask], dim=1)

        return side_info

    def calc_loss_valid(self, observed_data, cond_mask, observed_mask, side_info, is_train, tgt_t=None):
        loss_sum = 0
        for t in range(self.num_steps):
            loss, _, _ = self.calc_loss(
                observed_data, cond_mask, observed_mask, side_info, is_train, tgt_t=None, set_t=t
            )
            loss_sum += loss.detach()
        return loss_sum / self.num_steps

    def calc_loss(self, observed_data, cond_mask, observed_mask, side_info, is_train, tgt_t=None, set_t=-1):
        B, K, L = observed_data.shape

        if tgt_t != None:
            t = tgt_t
        elif is_train == 1:
            t = torch.randint(0, self.num_steps, [B], device=self.device)
        else:
            t = torch.full((B,), set_t, dtype=torch.long, device=self.device)

        current_alpha = self.alpha_torch[t]  # (B,1,1)
        noise = torch.randn_like(observed_data)

        noisy_data = (current_alpha.sqrt() * observed_data +
                      (1.0 - current_alpha).sqrt() * noise)

        total_input = self.set_input_to_diffmodel(noisy_data, observed_data, cond_mask)

        predicted, hidden_states = self.diffmodel(total_input, side_info, t, self.graph_layers)

        # Compute residual loss
        target_mask = observed_mask - cond_mask
        residual = (noise - predicted) * target_mask
        num_eval = target_mask.sum()
        loss = (residual ** 2).sum() / (num_eval if num_eval > 0 else 1)

        return loss, hidden_states, t

    def set_input_to_diffmodel(self, noisy_data, observed_data, cond_mask):
        """Prepare diffusion model input (B,2,K,L)."""
        cond_obs = (cond_mask * observed_data).unsqueeze(1)
        noisy_target = ((1 - cond_mask) * noisy_data).unsqueeze(1)
        return torch.cat([cond_obs, noisy_target], dim=1)

    def impute(self, observed_data, cond_mask, side_info, n_samples):
        """Perform diffusion-based imputation."""
        B, K, L = observed_data.shape
        imputed_samples = torch.zeros(B, n_samples, K, L, device=self.device)

        for i in range(n_samples):
            current_sample = torch.randn_like(observed_data)

            for t in range(self.num_steps - 1, -1, -1):
                cond_obs = (cond_mask * observed_data).unsqueeze(1)
                noisy_target = ((1 - cond_mask) * current_sample).unsqueeze(1)
                diff_input = torch.cat([cond_obs, noisy_target], dim=1)

                predicted, _ = self.diffmodel(
                    diff_input, side_info, torch.tensor([t], device=self.device), self.graph_layers
                )

                coeff1 = 1 / self.alpha_hat[t] ** 0.5
                coeff2 = (1 - self.alpha_hat[t]) / (1 - self.alpha[t]) ** 0.5
                current_sample = coeff1 * (current_sample - coeff2 * predicted)

                if t > 0:
                    noise = torch.randn_like(current_sample)
                    sigma = ((1.0 - self.alpha[t - 1]) / (1.0 - self.alpha[t]) * self.beta[t]) ** 0.5
                    current_sample += sigma * noise

            imputed_samples[:, i] = current_sample.detach()

        return imputed_samples

    def forward(self, batch, tgt_t=None, is_train=1):
        observed_data, observed_mask, observed_tp, _, _, cond_mask = self.process_data(batch)
        side_info = self.get_side_info(observed_tp, cond_mask)
        loss_func = self.calc_loss if is_train == 1 else self.calc_loss_valid
        return loss_func(observed_data, cond_mask, observed_mask, side_info, is_train, tgt_t)

    def evaluate(self, batch, n_samples):
        observed_data, observed_mask, observed_tp, gt_mask, cut_length, _ = self.process_data(batch)

        with torch.no_grad():
            cond_mask = gt_mask
            target_mask = observed_mask - cond_mask
            side_info = self.get_side_info(observed_tp, cond_mask)

            samples = self.impute(observed_data, cond_mask, side_info, n_samples)

            # avoid double evaluation
            for i in range(len(cut_length)):
                target_mask[i, ..., : cut_length[i].item()] = 0

        return samples, observed_data, target_mask, observed_mask, observed_tp

class CAPRI_Imputation(CAPRI_base):
    def __init__(self, config, device, graph_layers=None, adj=None, target_dim=20):
        super().__init__(target_dim, config, device, adj)
        self.graph_layers = graph_layers
        self.adj = adj

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()
        cut_length = batch["cut_length"].to(self.device).long()
        cond_mask = batch["cond_mask"].to(self.device).float()

        observed_data = observed_data.permute(0, 2, 1)
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)
        cond_mask = cond_mask.permute(0, 2, 1)

        return observed_data, observed_mask, observed_tp, gt_mask, cut_length, cond_mask


