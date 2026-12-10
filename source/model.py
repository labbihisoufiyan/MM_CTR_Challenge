import numpy as np, pyarrow.parquet as pq
import torch, torch.nn as nn, torch.nn.functional as F

N_LEVEL = 128

def fixed_list(table, col, width, dtype):
    a = table.column(col).combine_chunks()
    v = a.values.to_numpy(zero_copy_only=False)
    return v.reshape(-1, width).astype(dtype)

def load_item_tables(path, col="item_emb_d128",
                     tags_path="/content/data/item_info.parquet"):
    t = pq.read_table(path, columns=["item_id", col])
    ids = t.column("item_id").to_numpy()
    emb = fixed_list(t, col, 128, np.float32)
    ti = pq.read_table(tags_path, columns=["item_id", "item_tags"])
    tid = ti.column("item_id").to_numpy()
    tg = fixed_list(ti, "item_tags", 5, np.int64)
    n = int(max(ids.max(), tid.max())) + 1
    E = np.zeros((n, 128), np.float32)
    T = np.zeros((n, 5), np.int64)
    E[ids] = emb
    T[tid] = tg
    return E, T

def load_levels(n, path="/content/data/item_feature.parquet"):
    t = pq.read_table(path, columns=["item_id", "likes_level", "views_level"])
    ids = t.column("item_id").to_numpy()
    IL = np.zeros(n, np.int64)
    IV = np.zeros(n, np.int64)
    IL[ids] = np.clip(t.column("likes_level").to_numpy(), 0, N_LEVEL - 1)
    IV[ids] = np.clip(t.column("views_level").to_numpy(), 0, N_LEVEL - 1)
    return IL, IV

def to_gpu(x, dtype, device):
    return torch.from_numpy(np.asarray(x).astype(dtype)).to(device)

def load_split(path, device="cuda", has_label=True, limit=None, chunk=200_000):
    pf = pq.ParquetFile(path)
    n = pf.metadata.num_rows
    if limit:
        n = min(n, int(limit))
    out = {"seq": torch.zeros((n, 64), dtype=torch.int32, device=device),
           "item": torch.zeros(n, dtype=torch.int64, device=device)}
    if has_label:
        out["label"] = torch.zeros(n, dtype=torch.float32, device=device)
    ids = []
    cols = ["item_seq", "item_id"]
    cols = cols + (["label"] if has_label else ["ID"])
    pos = 0
    for b in pf.iter_batches(batch_size=chunk, columns=cols):
        if pos >= n:
            break
        k = min(b.num_rows, n - pos)
        sq = b.column("item_seq").values.to_numpy(zero_copy_only=False)
        sq = sq.reshape(-1, 64)[:k]
        out["seq"][pos:pos + k] = to_gpu(sq, np.int32, device)
        it = b.column("item_id").to_numpy()[:k]
        out["item"][pos:pos + k] = to_gpu(it, np.int64, device)
        if has_label:
            lab = b.column("label").to_numpy()[:k]
            out["label"][pos:pos + k] = to_gpu(lab, np.float32, device)
        else:
            ids.append(b.column("ID").to_numpy()[:k])
        pos += k
        del b, sq
    if not has_label:
        out["ID"] = np.concatenate(ids)
    return out

def seen_mask(seq, item):
    return (seq.long() == item.unsqueeze(1)).any(1)

class CrossLayer(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.w = nn.Linear(d, d)

    def forward(s, x0, x):
        return x0 * s.w(x) + x

class DCNv2(nn.Module):
    def __init__(s, emb, tags, il, iv, n_tags, d=64, n_cross=3,
                 mlp=(512, 256, 128), drop=0.3):
        super().__init__()
        s.register_buffer("emb", torch.from_numpy(emb))
        s.register_buffer("tags", torch.from_numpy(tags))
        s.register_buffer("il", torch.from_numpy(il))
        s.register_buffer("iv", torch.from_numpy(iv))
        s.proj = nn.Linear(128, d)
        s.lemb = nn.Embedding(N_LEVEL, d)
        s.vemb = nn.Embedding(N_LEVEL, d)
        s.tag_emb = nn.Embedding(n_tags, 16, padding_idx=0)
        s.att = nn.Sequential(nn.Linear(4 * d, 64), nn.ReLU(),
                              nn.Linear(64, 1))
        D = 4 * d + 16
        s.cross = nn.ModuleList([CrossLayer(D) for _ in range(n_cross)])
        layers, k = [], D
        for h in mlp:
            layers += [nn.Linear(k, h), nn.ReLU(), nn.Dropout(drop)]
            k = h
        s.deep = nn.Sequential(*layers)
        s.out = nn.Linear(D + k, 1)

    def item_repr(s, ids):
        return s.proj(s.emb[ids]) + s.lemb(s.il[ids]) + s.vemb(s.iv[ids])

    def forward(s, seq, item):
        seq = seq.long()
        mask = seq > 0
        m = mask.unsqueeze(-1).float()
        h = s.item_repr(seq)
        c = s.item_repr(item)
        hmean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        ce = c.unsqueeze(1).expand_as(h)
        a = s.att(torch.cat([h, ce, h * ce, h - ce], -1)).squeeze(-1)
        w = F.softmax(a.masked_fill(~mask, -1e4), dim=1).unsqueeze(-1)
        hatt = (w * h * m).sum(1)
        t = s.tags[item]
        tm = (t > 0).float().unsqueeze(-1)
        tag = (s.tag_emb(t) * tm).sum(1) / tm.sum(1).clamp(min=1)
        x0 = torch.cat([c, hmean, hatt, c * hatt, tag], -1)
        x = x0
        for layer in s.cross:
            x = layer(x0, x)
        z = torch.cat([x, s.deep(x0)], -1)
        return s.out(z).squeeze(-1)
