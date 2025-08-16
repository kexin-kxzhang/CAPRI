
import torch
import torch.nn.functional as F

def compute_correlation_matrix(x):
    B, C, K, L = x.shape
    x = x.permute(0, 2, 1, 3).reshape(B, K, C * L)
    x = x - x.mean(dim=2, keepdim=True)
    std = x.std(dim=2, keepdim=True) + 1e-6
    x = x / std
    corr = torch.matmul(x, x.transpose(1, 2)) / (C * L)  # (B, K, K)
    return corr

def correlation_alignment_loss(H_s, H_t):
    corr_s = compute_correlation_matrix(H_s)
    corr_t = compute_correlation_matrix(H_t)
    loss = F.mse_loss(corr_s, corr_t)
    return loss

def frequency_trend_alignment_loss(H_s, H_t):
    B, C, K, L = H_s.shape

    src_temporal = H_s.reshape(B, C * K, L) 
    tgt_temporal = H_t.reshape(B, C * K, L) 

    src_fft = torch.fft.fft(src_temporal, dim=-1) 
    tgt_fft = torch.fft.fft(tgt_temporal, dim=-1) 

    freq_cutoff = max(2, L // 4)
    src_trend = torch.abs(src_fft[:, :, :freq_cutoff]) 
    tgt_trend = torch.abs(tgt_fft[:, :, :freq_cutoff])

    src_trend_norm = F.normalize(src_trend, dim=2) 
    tgt_trend_norm = F.normalize(tgt_trend, dim=2) 

    similarity = F.cosine_similarity(src_trend_norm, tgt_trend_norm, dim=2) 

    return 1 - similarity.mean()