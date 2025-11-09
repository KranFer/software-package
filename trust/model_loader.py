import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

# ---------- GNN utils ----------
def build_edge_index_complete(num_nodes: int, device="cpu") -> torch.Tensor:
    """Создание полного графа с self-loop и связями центр <-> соседи."""
    src, dst = [], []
    for i in range(num_nodes):
        src.append(i)
        dst.append(i)  # self-loop
    for j in range(1, num_nodes):
        src.extend([0, j])
        dst.extend([j, 0])
    return torch.tensor([src, dst], dtype=torch.long, device=device)

def make_block_diag_edge_index(edge_single: torch.Tensor, num_graphs: int) -> torch.Tensor:
    N = int(edge_single.max().item() + 1)
    offsets = torch.arange(num_graphs, device=edge_single.device) * N
    return torch.cat([edge_single + offset for offset in offsets], dim=1)

# ---------- CAMGAT ----------
class CAMGAT(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, heads=4,
                 transformer_dim=128, n_transformer_heads=4,
                 num_transformer_layers=2, temporal_rnn_dim=64,
                 num_mem_tokens=2, use_gru_fallback=False, dropout=0.1,
                 max_neighbors=20, max_timesteps=30, device="cpu"):
        super().__init__()
        self.in_dim = in_dim
        self.gat_in_dim = in_dim + 2  # + similarity + causality flag
        self.max_neighbors = max_neighbors
        self.max_timesteps = max_timesteps
        self.device = device

        self.gat1 = GATConv(self.gat_in_dim, hidden_dim, heads=heads, concat=True)
        self.gat2 = GATConv(hidden_dim * heads, hidden_dim, heads=1, concat=False)
        self.res_proj = nn.Linear(self.gat_in_dim, hidden_dim)
        self.node_out = hidden_dim

        self.use_gru_fallback = use_gru_fallback
        if use_gru_fallback:
            self.temporal_rnn = nn.GRU(hidden_dim, temporal_rnn_dim, batch_first=True)
            self.temporal_out_dim = temporal_rnn_dim
        else:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=n_transformer_heads,
                dim_feedforward=transformer_dim, batch_first=True, dropout=dropout
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
            self.num_mem_tokens = num_mem_tokens
            self.mem_tokens = nn.Parameter(torch.randn(num_mem_tokens, hidden_dim))
            self.temporal_out_dim = hidden_dim

        self.fc = nn.Sequential(
            nn.Linear(self.temporal_out_dim, max(8, self.temporal_out_dim // 2)),
            nn.ReLU(),
            nn.Linear(max(8, self.temporal_out_dim // 2), 1),
            nn.Sigmoid()
        )
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

        # edge_index_template для ускорения, НЕ в state_dict
        self.edge_index_template = make_block_diag_edge_index(
            build_edge_index_complete(self.max_neighbors + 1, device),
            num_graphs=self.max_timesteps * self.max_neighbors
        )

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for conv in (getattr(self, 'gat1', None), getattr(self, 'gat2', None)):
            if conv is not None and hasattr(conv, 'reset_parameters'):
                conv.reset_parameters()

    def forward(self, self_feats, neigh_feats, neigh_mask, causality_flags=None):
        device = self_feats.device
        B, T, N, F_in = neigh_feats.shape
        K = B * T
        G = N + 1

        # ---- similarity ----
        minF = min(self_feats.shape[2], F_in, self.in_dim)
        center_n = F.normalize(self_feats[..., :minF].reshape(K, 1, minF), p=2, dim=-1)
        neigh_n = F.normalize(neigh_feats[..., :minF].reshape(K, N, minF), p=2, dim=-1)
        sims = ((center_n * neigh_n).sum(-1)).clamp(0,1)  # (K,N)

        # ---- causality flags ----
        if causality_flags is None:
            caus_flags = torch.zeros((B, T, N), device=device)
        else:
            caus_flags = causality_flags.float().to(device)
            if caus_flags.dim() == 2:
                caus_flags = caus_flags.unsqueeze(1).expand(-1, T, -1)

        # ---- build node features ----
        centers_base = self_feats.reshape(K, -1)
        if centers_base.shape[-1] < self.in_dim:
            pad_c = torch.zeros((K, self.in_dim - centers_base.shape[-1]), device=device)
            centers_base = torch.cat([centers_base, pad_c], dim=-1)
        else:
            centers_base = centers_base[:, :self.in_dim]
        centers_exp = torch.cat([centers_base, torch.zeros((K, 2), device=device)], dim=-1).unsqueeze(1)

        if neigh_feats.shape[-1] < self.in_dim:
            pad_n = torch.zeros((K, N, self.in_dim - neigh_feats.shape[-1]), device=device)
            neigh_base = torch.cat([neigh_feats.reshape(K, N, -1), pad_n], dim=-1)
        else:
            neigh_base = neigh_feats.reshape(K, N, self.in_dim)

        neigh_gat = torch.cat([neigh_base,
                               sims.view(K, N, 1),
                               caus_flags.view(K, N, 1)], dim=-1)
        X_all = torch.cat([centers_exp, neigh_gat], dim=1).reshape(K*G, self.gat_in_dim)

        # ---- GAT ----
        edge_index = make_block_diag_edge_index(build_edge_index_complete(G, device), K)
        h1 = F.elu(self.gat1(X_all, edge_index))
        h2 = F.elu(self.gat2(h1, edge_index) + self.res_proj(X_all))
        h_block = h2.reshape(K, G, -1)
        neigh_emb = h_block[:, 1:, :].reshape(B, T, N, -1).permute(0,2,1,3).contiguous()

        # ---- temporal ----
        Bn, Nn, Tn, H = neigh_emb.shape
        neigh_flat = neigh_emb.reshape(Bn*Nn, Tn, H)

        if self.use_gru_fallback:
            _, h_n = self.temporal_rnn(neigh_flat)
            pooled = h_n[-1].reshape(Bn, Nn, -1)
        else:
            mem = self.mem_tokens.unsqueeze(0).expand(Bn*Nn, -1, -1).to(device)
            inp = torch.cat([mem, neigh_flat], dim=1)
            trans_out = self.transformer(inp)
            pooled = trans_out[:, self.num_mem_tokens:, :].mean(1).reshape(Bn, Nn, -1)

        logits = self.fc(self.dropout(pooled)).squeeze(-1)
        return logits

# ---------- ModelLoader ----------
class ModelLoader:
    def __init__(self, model_path: str, in_dim: int = 10, device: str = "cpu"):
        self.device = device
        self.model = CAMGAT(in_dim=in_dim, device=device).to(device)
        state_dict = torch.load(model_path, map_location=device)
        # игнорируем missing keys (edge_index_template)
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()

    def infer_batch(self, batch: dict):
        """
        batch: dict с ключами 'self_features', 'neighbors_features', 'neighbor_mask'
               значения — numpy массивы
        """
        batch_torch = {k: torch.from_numpy(v).float().to(self.device) for k, v in batch.items()}
        start_time = time.time()
        with torch.no_grad():
            trust = self.model(
                batch_torch["self_features"],
                batch_torch["neighbors_features"],
                batch_torch["neighbor_mask"]
            )
        elapsed = (time.time() - start_time) * 1000  # в миллисекундах
        print(f"[MODEL] infer_batch finished in {elapsed:.2f} ms")
        return trust.cpu().numpy()
