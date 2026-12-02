"""ASMSG v3 model (PHASE2): verbatim copy of asmsg_model_v2.py with ONE
functional change -- ASMSGv2.__init__ gains an `in_dims` parameter
(default {"rna": 640, "drug": 384, "disease": 128}, the v2 hardcoded
values) and the three input projections are built from it. This is
what lets the similarity graph (RNA 2483-d, disease 1094-d) run
without editing v2. Everything else is identical to v2.

Original v2 docstring follows.
---
ASMSG v2 model: HeteroSAGE matching v1 dims, reverse convs actually fed.

Optional flags (both OFF by default; code does exactly what the flags say):
 ssl=True          : edge-dropout augmentation view + InfoNCE loss on RNA
                     embeddings, returned by ssl_loss().
 gated_fusion=True : aggregation uses learnable per-edge-type gates,
                     SOFTMAX-normalised over the edge types feeding each
                     destination node type (see _layer_gated). Honest no-op
                     case: a destination fed by a single edge type gets
                     softmax weight exactly 1.0, so its gate has no effect
                     (in this graph: 'disease' and 'drug'; only 'rna', fed
                     by two reverse edge types, is genuinely gated).
Dropout 0.3 in the link head, as v1.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, HeteroConv, Linear

EDGE_TYPES = [
    ("rna", "associates_with", "disease"),
    ("rna", "interacts_with", "drug"),
    ("disease", "rev_associates_with", "rna"),
    ("drug", "rev_interacts_with", "rna"),
]

class ASMSGv2(nn.Module):
    def __init__(self, hidden_channels=128, num_layers=2, dropout=0.3,
                 ssl=False, gated_fusion=False, edge_drop_p=0.2, temperature=0.2,
                 in_dims={"rna": 640, "drug": 384, "disease": 128}):  # v3: was hardcoded in v2
        super().__init__()
        self.ssl, self.gated_fusion = ssl, gated_fusion
        self.edge_drop_p, self.temperature = edge_drop_p, temperature
        self.lin_dict = nn.ModuleDict({
            "rna": Linear(in_dims["rna"], hidden_channels),
            "drug": Linear(in_dims["drug"], hidden_channels),
            "disease": Linear(in_dims["disease"], hidden_channels),
        })
        self.convs, self.gates = nn.ModuleList(), nn.ModuleList()
        for _ in range(num_layers):
            if gated_fusion:
                self.convs.append(nn.ModuleDict({
                    "__".join(et): SAGEConv(hidden_channels, hidden_channels) for et in EDGE_TYPES}))
                self.gates.append(nn.ParameterDict({
                    "__".join(et): nn.Parameter(torch.zeros(1)) for et in EDGE_TYPES}))
            else:
                self.convs.append(HeteroConv(
                    {et: SAGEConv(hidden_channels, hidden_channels) for et in EDGE_TYPES}, aggr="mean"))
        self.predictor = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_channels, 1))

    def _layer_gated(self, layer, h, edge_index_dict):
        convs, gates = self.convs[layer], self.gates[layer]
        # First pass: per-type outputs grouped by destination.
        by_dst = {}
        for et in EDGE_TYPES:
            if et not in edge_index_dict:
                continue
            src, _, dst = et
            out = convs["__".join(et)]((h[src], h[dst]), edge_index_dict[et])
            by_dst.setdefault(dst, []).append((et, out))
        agg = {}
        for dst, items in by_dst.items():
            # Softmax over the gate logits of the types feeding THIS
            # destination (weights sum to 1 per destination; a single-type
            # destination therefore gets weight 1.0 -- a true no-op).
            logits = torch.stack([gates["__".join(et)].reshape(()) for et, _ in items])
            weights = torch.softmax(logits, dim=0)
            agg[dst] = sum(w * out for w, (_, out) in zip(weights, items))
        return {k: agg[k] if k in agg else v for k, v in h.items()}

    def forward(self, x_dict, edge_index_dict):
        h = {k: F.relu(self.lin_dict[k](x)) for k, x in x_dict.items()}
        for i in range(len(self.convs)):
            h = self._layer_gated(i, h, edge_index_dict) if self.gated_fusion \
                else self.convs[i](h, edge_index_dict)
            h = {k: F.relu(v) for k, v in h.items()}
        return h

    def predict_link(self, rna_emb, other_emb):
        z = torch.cat([rna_emb, other_emb], dim=-1)
        return self.predictor(z).squeeze(-1)  # logits

    # --- SSL (only used when ssl=True) ---
    def _drop_edges(self, edge_index_dict):
        out = {}
        for et, ei in edge_index_dict.items():
            if ei.size(1) == 0:
                out[et] = ei; continue
            keep = torch.rand(ei.size(1), device=ei.device) > self.edge_drop_p
            out[et] = ei[:, keep]
        return out

    def ssl_loss(self, x_dict, edge_index_dict):
        """InfoNCE between RNA embeddings of two edge-dropout views."""
        h1 = self.forward(x_dict, edge_index_dict)["rna"]
        h2 = self.forward(x_dict, self._drop_edges(edge_index_dict))["rna"]
        h1, h2 = F.normalize(h1, dim=-1), F.normalize(h2, dim=-1)
        logits = (h1 @ h2.T) / self.temperature
        labels = torch.arange(h1.size(0), device=h1.device)
        return F.cross_entropy(logits, labels)
