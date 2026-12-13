"""Final improved model: GloVe + 2-layer BiLSTM (32 units) + attention (stop-words kept).

Interface (INTERFACE.md):  build_model(cfg, emb_matrix) -> torch.nn.Module
    forward(x, mask) -> logits of shape [batch]   (x: token ids, mask: 1 = real token, 0 = padding)
"""
import re
import string

import torch
import torch.nn as nn


def keep_stopwords(text, mode="paper"):
    """Preprocessing used by the improved model: lowercase, strip html breaks and punctuation, KEEP stop-words."""
    text = re.sub(r"<br\s*/?>", " ", str(text)).lower()
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    return " ".join(text.split())


class AttnBiLSTM(nn.Module):
    def __init__(self, emb):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(torch.as_tensor(emb, dtype=torch.float32),
                                                      freeze=False, padding_idx=0)
        self.drop = nn.Dropout(0.2)
        self.lstm = nn.LSTM(300, 32, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.att = nn.Linear(64, 1)
        self.fc = nn.Linear(64, 1)

    def forward(self, x, mask):
        h, _ = self.lstm(self.drop(self.embedding(x)))
        w = self.att(h).squeeze(-1).masked_fill(mask == 0, -1e9).softmax(1)
        return self.fc(self.drop((w.unsqueeze(-1) * h).sum(1))).squeeze(-1)


def build_model(cfg, emb_matrix):
    """cfg is accepted for the common interface; the improved model uses fixed hyper-parameters."""
    return AttnBiLSTM(emb_matrix)


def make_optimizer(model):
    """RMSprop; weight decay (L2) on LSTM / attention / classifier weights, none on the embedding and biases."""
    decay = [p for n, p in model.named_parameters() if not n.startswith("embedding.") and not n.endswith("bias")]
    ids = {id(p) for p in decay}
    rest = [p for p in model.parameters() if id(p) not in ids]
    return torch.optim.RMSprop([{"params": decay, "weight_decay": 0.0005},
                                {"params": rest, "weight_decay": 0.0}], lr=2e-4, alpha=0.9, eps=1e-7)
