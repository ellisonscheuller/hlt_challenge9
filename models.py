
import torch
import torch.nn as nn
from transformer_encoder.utils import PositionalEncoding
import torch.nn.functional as F


class TransformerBlock(nn.Module):
    def __init__(self, embed_size, num_heads, dropout=0.1, ff_hidden_mult=4):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=embed_size, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_size)
        self.dropout1 = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(embed_size, ff_hidden_mult * embed_size),
            nn.GELU(),
            nn.Linear(ff_hidden_mult * embed_size, embed_size)
        )
        self.norm2 = nn.LayerNorm(embed_size)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_output, attn_weights = self.mha(x, x, x, key_padding_mask=mask, need_weights=True)
        x = self.norm1(x + self.dropout1(attn_output))

        ff_output = self.ffn(x)
        x = self.norm2(x + self.dropout2(ff_output))

        return x, attn_weights
    
    
class TransformerEncoder(nn.Module):
    def __init__(self, num_features, embed_size, num_particles, num_heads=8, num_layers=4, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(num_features, embed_size)
        self.pos_enc = PositionalEncoding(embed_size, max_len=num_particles, dropout=dropout)
        self.layers = nn.ModuleList([
            TransformerBlock(embed_size, num_heads, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, mask=None):
        x = self.input_proj(x)
        x = self.pos_enc(x)
        for layer in self.layers:
            x, attn_weights = layer(x, mask)
        return x, attn_weights 
    

class Predictor(nn.Module):
    def __init__(self, embed_size, num_heads, num_layers, seq_length, dropout=0.1):
        super().__init__()
        self.embed_size = embed_size
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_size))

        self.pos_enc = PositionalEncoding(embed_size, max_len=seq_length, dropout=dropout)

        self.layers = nn.ModuleList([
            TransformerBlock(embed_size, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_size)
        self.projection = nn.Linear(embed_size, embed_size)

    def forward(self, context, transformer_mask, masks_target):
        batch_size, seq_len, _ = context.shape

        mask_token_expanded = self.mask_token.expand(batch_size, seq_len, -1)
        input_tokens = torch.where(masks_target.unsqueeze(-1) == 1, mask_token_expanded, context)

        x = self.pos_enc(input_tokens)

        for layer in self.layers:
            x, attn_weights = layer(x, mask=transformer_mask)

        x = self.norm(x)
        x = self.projection(x)
        return x, attn_weights

    
class Classifier(nn.Module):
    def __init__(self, embed_size, num_clusters):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(embed_size, num_clusters),
        )

    def forward(self, x):
        return self.classifier(x)
    
class LinearProbe(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.probe = nn.Linear(input_dim, num_classes)
    def forward(self, x):
        return self.probe(x)


class MaskingAgent(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))   
        logits = self.fc2(x).squeeze(-1) 
        return torch.sigmoid(logits)  


class EvalMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.net(x)