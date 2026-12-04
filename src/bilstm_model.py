import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.weight_ih = nn.Parameter(torch.empty(4 * hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(4 * hidden_size, hidden_size))
        self.bias = nn.Parameter(torch.empty(4 * hidden_size))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_ih)
        nn.init.orthogonal_(self.weight_hh)
        nn.init.zeros_(self.bias)
        
        H = self.hidden_size
        self.bias.data[H : 2 * H].fill_(1.0)

    def forward(self, x_t, h_prev, c_prev):
        gates = F.linear(x_t, self.weight_ih, self.bias) + F.linear(h_prev, self.weight_hh)
        i, f, g, o = gates.chunk(4, dim=-1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c_t = f * c_prev + i * g
        h_t = o * torch.tanh(c_t)

        return h_t, c_t


class CustomBiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, dropout=0.0, recurrent_dropout=0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.recurrent_dropout = recurrent_dropout

        self.fwd_cell = CustomLSTMCell(input_size, hidden_size)
        self.bwd_cell = CustomLSTMCell(input_size, hidden_size)

    def _make_dropout_mask(self, shape, p, device, dtype):
        if not self.training or p <= 0.0:
            return None
        keep_prob = 1.0 - p
        return torch.empty(shape, device=device, dtype=dtype).bernoulli_(keep_prob) / keep_prob

    def forward(self, x):
        B, T, D = x.shape
        H = self.hidden_size

        h_f = torch.zeros(B, H, device=x.device, dtype=x.dtype)
        c_f = torch.zeros(B, H, device=x.device, dtype=x.dtype)
        in_mask_f = self._make_dropout_mask((B, D), self.dropout, x.device, x.dtype)
        rec_mask_f = self._make_dropout_mask((B, H), self.recurrent_dropout, x.device, x.dtype)

        fwd_outputs = []
        for t in range(T):
            x_t = x[:, t, :]
            if in_mask_f is not None:
                x_t = x_t * in_mask_f
            if rec_mask_f is not None:
                h_f = h_f * rec_mask_f
            h_f, c_f = self.fwd_cell(x_t, h_f, c_f)
            fwd_outputs.append(h_f)

        h_b = torch.zeros(B, H, device=x.device, dtype=x.dtype)
        c_b = torch.zeros(B, H, device=x.device, dtype=x.dtype)
        in_mask_b = self._make_dropout_mask((B, D), self.dropout, x.device, x.dtype)
        rec_mask_b = self._make_dropout_mask((B, H), self.recurrent_dropout, x.device, x.dtype)

        bwd_outputs = [None] * T
        for t in reversed(range(T)):
            x_t = x[:, t, :]
            if in_mask_b is not None:
                x_t = x_t * in_mask_b
            if rec_mask_b is not None:
                h_b = h_b * rec_mask_b
            h_b, c_b = self.bwd_cell(x_t, h_b, c_b)
            bwd_outputs[t] = h_b

        fwd_seq = torch.stack(fwd_outputs, dim=1)
        bwd_seq = torch.stack(bwd_outputs, dim=1)
        out = torch.cat([fwd_seq, bwd_seq], dim=-1)

        return out


class PaperBiLSTM(nn.Module):
    def __init__(self, emb_matrix, hidden_size=16, emb_dropout=0.3,
                 input_dropout=0.3, recurrent_dropout=0.3, freeze_emb=False):
        super().__init__()
        _, emb_dim = emb_matrix.shape

        self.embedding = nn.Embedding.from_pretrained(
            torch.as_tensor(emb_matrix, dtype=torch.float32),
            freeze=freeze_emb,
            padding_idx=0,
        )
        self.emb_drop = nn.Dropout(emb_dropout)

        self.lstm = CustomBiLSTM(
            input_size=emb_dim,
            hidden_size=hidden_size,
            dropout=input_dropout,
            recurrent_dropout=recurrent_dropout,
        )

        self.fc = nn.Linear(4 * hidden_size, 1)

    def forward(self, x, mask=None):
        emb = self.emb_drop(self.embedding(x))            # (B, L, 300)
        seq_out = self.lstm(emb)                          # (B, L, 32)

        max_pool = seq_out.max(dim=1).values              # (B, 32)
        avg_pool = seq_out.mean(dim=1)                    # (B, 32)
        pooled = torch.cat([max_pool, avg_pool], dim=-1)  # (B, 64)

        return self.fc(pooled).squeeze(-1)                # (B,)


def build_model(cfg, emb_matrix):
    model_cfg = cfg.get("model", {})
    emb_cfg = cfg.get("embedding", {})

    return PaperBiLSTM(
        emb_matrix=emb_matrix,
        hidden_size=model_cfg.get("hidden_size", 16),
        emb_dropout=model_cfg.get("emb_dropout", 0.3),
        input_dropout=model_cfg.get("dropout", 0.3),
        recurrent_dropout=model_cfg.get("recurrent_dropout", 0.3),
        freeze_emb=emb_cfg.get("freeze", False),
    )
