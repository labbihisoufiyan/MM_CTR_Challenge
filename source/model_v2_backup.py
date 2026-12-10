import numpy as np, pyarrow.parquet as pq, torch, torch.nn as nn, torch.nn.functional as F

def fixed_list(table, col, width, dtype):
    a = table.column(col).combine_chunks()
    return a.values.to_numpy(zero_copy_only=False).reshape(-1, width).astype(dtype)

def load_item_tables(path, col="item_emb_d128", tags_path="/content/data/item_info.parquet"):
    t = pq.read_table(path)
    ids = t.column("item_id").to_numpy()
    emb = fixed_list(t, col, 128, np.float32)
    ti = pq.read_table(tags_path, columns=["item_id", "item_tags"])
    tid = ti.column("item_id").to_numpy()
    tg = fixed_list(ti, "item_tags", 5, np.int64)
    n = int(max(ids.max(), tid.max())) + 1
    E = np.zeros((n, 128), np.float32); T = np.zeros((n, 5), np.int64)
    E[ids] = emb; T[tid] = tg
    return E, T

def load_split(path, has_label=True):
    t = pq.read_table(path)
    d = {"seq": fixed_list(t, "item_seq", 64, np.int32),
         "item": t.column("item_id").to_numpy().astype(np.int64),
         "likes": t.column("likes_level").to_numpy().astype(np.int64),
         "views": t.column("views_level").to_numpy().astype(np.int64)}
    if has_label: d["label"] = t.column("label").to_numpy().astype(np.float32)
    else: d["ID"] = t.column("ID").to_numpy()
    return d

N_LEVEL = 128

class CrossLayer(nn.Module):
    def __init__(s, d):
        super().__init__(); s.w = nn.Linear(d, d)
    def forward(s, x0, x): return x0 * s.w(x) + x

class DCNv2(nn.Module):
    """DCN v2 + attention cible/historique.
    Chaque item (cible ET historique) = [proj(emb multimodal gelé) || embedding ID appris]."""
    def __init__(s, emb, tags, n_tags, d=64, n_cross=3, mlp=(512, 256, 128), drop=0.3, d_id=32):
        super().__init__()
        s.register_buffer("emb", torch.from_numpy(emb))
        s.register_buffer("tags", torch.from_numpy(tags))
        s.proj = nn.Linear(128, d)
        s.id_emb = nn.Embedding(emb.shape[0], d_id, padding_idx=0)
        s.tag_emb = nn.Embedding(n_tags, 16, padding_idx=0)
        s.like_emb = nn.Embedding(N_LEVEL, 8)
        s.view_emb = nn.Embedding(N_LEVEL, 8)
        q = d + d_id
        s.att = nn.Sequential(nn.Linear(4 * q, 64), nn.ReLU(), nn.Linear(64, 1))
        D = 4 * q + 16 + 8 + 8
        s.cross = nn.ModuleList([CrossLayer(D) for _ in range(n_cross)])
        layers, k = [], D
        for h in mlp: layers += [nn.Linear(k, h), nn.ReLU(), nn.Dropout(drop)]; k = h
        s.deep = nn.Sequential(*layers)
        s.out = nn.Linear(D + k, 1)

    def item_repr(s, ids):
        return torch.cat([s.proj(s.emb[ids]), s.id_emb(ids)], -1)

    def forward(s, seq, item, likes, views):
        seq = seq.long()
        mask = (seq > 0) & (seq != item.unsqueeze(1))
        m = mask.unsqueeze(-1).float()
        h = s.item_repr(seq)
        c = s.item_repr(item)
        hmean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        ce = c.unsqueeze(1).expand_as(h)
        a = s.att(torch.cat([h, ce, h * ce, h - ce], -1)).squeeze(-1)
        w = F.softmax(a.masked_fill(~mask, -1e4), dim=1).unsqueeze(-1)
        hatt = (w * h * m).sum(1)
        t = s.tags[item]; tm = (t > 0).float().unsqueeze(-1)
        tag = (s.tag_emb(t) * tm).sum(1) / tm.sum(1).clamp(min=1)
        x0 = torch.cat([c, hmean, hatt, c * hatt, tag,
                        s.like_emb(likes.clamp(0, N_LEVEL - 1)),
                        s.view_emb(views.clamp(0, N_LEVEL - 1))], -1)
        x = x0
        for layer in s.cross: x = layer(x0, x)
        return s.out(torch.cat([x, s.deep(x0)], -1)).squeeze(-1)
