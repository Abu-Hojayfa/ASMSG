import torch
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class Attention(nn.Module):
    def __init__(self, in_size, hidden_size=128):
        super(Attention, self).__init__()
        self.project = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False)
        )

    def forward(self, z):
        w = self.project(z)
        beta = torch.softmax(w, dim=1)
        return (beta * z).sum(1), beta


class AvgReadout(nn.Module):
    def __init__(self):
        super(AvgReadout, self).__init__()

    def forward(self, seq, msk=None):
        if msk is None:
            return torch.mean(seq, 0)
        msk = torch.unsqueeze(msk, -1)
        return torch.sum(seq * msk, 0) / torch.sum(msk)


class LogReg(nn.Module):
    def __init__(self, hid_dim, n_classes):
        super(LogReg, self).__init__()
        self.fc = nn.Linear(hid_dim, n_classes)

    def forward(self, x):
        return self.fc(x)


class Discriminator(nn.Module):
    def __init__(self, dim):
        super(Discriminator, self).__init__()
        self.fn = nn.Bilinear(dim, dim, 1)

    def forward(self, h1, h2, h3, h4, c1, c2):
        c_x1 = c1.expand_as(h1).contiguous()
        c_x2 = c2.expand_as(h2).contiguous()

        # positive pairs
        sc_1 = self.fn(h1, c_x1).squeeze(1)
        sc_2 = self.fn(h2, c_x2).squeeze(1)

        # negative pairs
        sc_3 = self.fn(h3, c_x1).squeeze(1)
        sc_4 = self.fn(h4, c_x2).squeeze(1)

        return th.cat((sc_1, sc_2, sc_3, sc_4))


class GCN(nn.Module):
    def __init__(self, nfeat, nhid, out, dropout=0.5, cached=False):
        super(GCN, self).__init__()
        self.gc1 = GCNConv(nfeat, nhid, cached=cached)
        self.prelu1 = nn.PReLU(nhid)
        self.gc2 = GCNConv(nhid, out, cached=cached)
        self.prelu2 = nn.PReLU(out)
        self.dropout = dropout

    def forward(self, x, adj):
        x = self.prelu1(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.prelu2(self.gc2(x, adj))
        return x


class SSCLMD(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, decoder1,
                 task_type='LDA', num_lnc=386, num_dis=316,
                 dropout=0.5, att_hidden=None):
        super(SSCLMD, self).__init__()
        self.task_type = task_type
        self.num_lnc = num_lnc
        self.num_dis = num_dis

        # Paper uses 128 attention hidden size for LDA, 16 for MDA/LMI
        if att_hidden is None:
            att_hidden = 128 if task_type == 'LDA' else 16

        # encoder1 always uses s_graph, encoder2 always uses f_graph (safe to cache)
        # encoder3 alternates between s_graph and f_graph, so keep cached=False
        self.encoder1 = GCN(in_dim, hid_dim, out_dim, dropout=dropout, cached=True)
        self.encoder2 = GCN(in_dim, hid_dim, out_dim, dropout=dropout, cached=True)
        self.encoder3 = GCN(in_dim, hid_dim, out_dim, dropout=dropout, cached=False)
        self.encoder4 = GCN(in_dim, hid_dim, out_dim, dropout=dropout, cached=False)

        self.pooling = AvgReadout()
        self.attention = Attention(out_dim, hidden_size=att_hidden)

        self.disc = Discriminator(out_dim)
        self.act_fn = nn.Sigmoid()

        self.local_mlp = nn.Linear(out_dim, out_dim)
        self.global_mlp = nn.Linear(out_dim, out_dim)

        self.decoder1 = nn.Linear(out_dim * 4, decoder1)
        self.decoder2 = nn.Linear(decoder1, 1)

    def forward(self, data_s, data_f, idx):
        feat = data_s.x
        s_graph = getattr(data_s, "adj_t", data_s.edge_index)
        shuff_feat = data_f.x
        f_graph = getattr(data_f, "adj_t", data_f.edge_index)

        h1 = self.local_mlp(self.encoder1(feat, s_graph))
        h2 = self.local_mlp(self.encoder2(feat, f_graph))

        h3 = self.local_mlp(self.encoder1(shuff_feat, s_graph))
        h4 = self.local_mlp(self.encoder2(shuff_feat, f_graph))

        h5 = self.encoder3(feat, s_graph)
        h6 = self.encoder3(feat, f_graph)

        c1 = self.act_fn(self.global_mlp(self.pooling(h1)))
        c2 = self.act_fn(self.global_mlp(self.pooling(h2)))

        out = self.disc(h1, h2, h3, h4, c1, c2)
        h_com = (h5 + h6) / 2

        emb = torch.stack([h1, h2, h_com], dim=1)
        emb, _ = self.attention(emb)

        # Node order in unified graph: [lncRNA (0..num_lnc), disease (num_lnc..num_lnc+num_dis), miRNA (...)]
        mi_offset = self.num_lnc + self.num_dis
        if self.task_type == 'LDA':
            entity1 = emb[idx[0]]
            entity2 = emb[idx[1] + self.num_lnc]
        elif self.task_type == 'MDA':
            entity1 = emb[idx[0] + mi_offset]
            entity2 = emb[idx[1] + self.num_lnc]
        elif self.task_type == 'LMI':
            entity1 = emb[idx[0]]
            entity2 = emb[idx[1] + mi_offset]
        else:
            raise ValueError(f"Unsupported task_type: {self.task_type}")

        # Multi-relationship modeling decoder
        add = entity1 + entity2
        product = entity1 * entity2
        concatenate = torch.cat((entity1, entity2), dim=1)
        feature = torch.cat((add, product, concatenate), dim=1)

        log1 = F.relu(self.decoder1(feature))
        log = self.decoder2(log1)
        return out, log
