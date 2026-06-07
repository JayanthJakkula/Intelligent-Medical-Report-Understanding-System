import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        """
        Sinusoidal Positional Encoding implemented from scratch.
        Formula:
          PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
          PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
        """
        super().__init__()
        self.d_model = d_model
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * -(math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        x: tensor of shape (batch_size, seq_len, d_model)
        """
        seq_len = x.size(1)
        # Add PE to input embedding representation
        return x + self.pe[:, :seq_len]


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        """
        Multi-Head Self-Attention implemented from scratch.
        """
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"
        
        # Query, Key, Value projections
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        
        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)
        
    def forward(self, x, mask=None):
        """
        x: shape (B, L, D)
        mask: shape (B, 1, 1, L) or (B, 1, L) indicating non-padded positions
        """
        B, L, D = x.size()
        
        # 1. Project to Q, K, V and split into heads
        # Shape: (B, L, H, D_head) -> Transpose to (B, H, L, D_head)
        Q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 2. Compute Scaled Dot-Product Attention scores: (B, H, L, L)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        if mask is not None:
            # Reshape mask to match scores dimension (B, 1, 1, L)
            # mask has shape (B, L) with values 1 for real tokens, 0 for pad
            # We want it to mask out keys (which is the last dimension of scores)
            expanded_mask = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
            scores = scores.masked_fill(expanded_mask == 0, -1e9)
            
        # 3. Softmax to get attention weights: (B, H, L, L)
        attn_weights = F.softmax(scores, dim=-1)
        
        # 4. Multiply attention weights by V: (B, H, L, D_head)
        context = torch.matmul(attn_weights, V)
        
        # 5. Concatenate heads and project output
        # Transpose back to (B, L, H, D_head) -> view (B, L, D)
        context = context.transpose(1, 2).contiguous().view(B, L, D)
        output = self.out_proj(context)
        
        return output, attn_weights


class BaselineModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=64, num_classes=5):
        """
        Baseline model: Embedding -> Dense (Average Pooling) -> Dense Output
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        # x shape: (B, L)
        embedded = self.embedding(x)  # (B, L, E)
        
        # Average pooling over the sequence dimension (dim 1)
        pooled = torch.mean(embedded, dim=1)  # (B, E)
        
        out = self.fc1(pooled)  # (B, H)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)  # (B, C)
        return out


class SelfAttentionModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, num_heads=4, hidden_dim=64, num_classes=5, max_len=500):
        """
        Self-Attention model: Embedding -> Positional Encoding -> MultiHeadAttention -> AvgPooling -> Output
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_encoder = SinusoidalPositionalEncoding(embed_dim, max_len)
        self.attention = MultiHeadSelfAttention(embed_dim, num_heads)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x, mask=None):
        # x shape: (B, L)
        embedded = self.embedding(x)  # (B, L, E)
        
        # Scale embeddings standardly
        embedded = embedded * math.sqrt(embedded.size(-1))
        
        # Add positional encodings
        x_pe = self.pos_encoder(embedded)  # (B, L, E)
        
        # Attention forward pass
        # attn_out: (B, L, E)
        # attn_weights: (B, H, L, L)
        attn_out, attn_weights = self.attention(x_pe, mask)
        
        # Average pooling over the sequence
        pooled = torch.mean(attn_out, dim=1)  # (B, E)
        
        out = self.fc1(pooled)  # (B, H)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)  # (B, C)
        
        return out, attn_weights
