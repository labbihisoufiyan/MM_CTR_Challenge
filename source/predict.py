import sys, json, gc
import numpy as np, pandas as pd, torch
sys.path.append("/content/drive/MyDrive/MM_CTR_Challenge/source")
from model import *

BASE = "/content/drive/MyDrive/MM_CTR_Challenge"
DATA = "/content/data"

def predict_test(tag):
    with open(f"{BASE}/outputs/task2/training_config_{tag}.json") as fh:
        cfg = json.load(fh)
    E, T = load_item_tables(cfg["emb_path"], cfg["col"])
    IL, IV = load_levels(E.shape[0])
    model = DCNv2(E, T, IL, IV, cfg["n_tags"], cfg["d"], drop=cfg["drop"])
    model = model.cuda()
    sd = torch.load(f"{BASE}/outputs/task2/best_dcnv2_{tag}.pt")
    model.load_state_dict(sd)
    model.eval()
    del E, T
    gc.collect()
    g = load_split(f"{DATA}/test.parquet", "cuda", has_label=False)
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(g["item"]), 8192):
            sl = slice(i, i + 8192)
            lg = model(g["seq"][sl], g["item"][sl]).float()
            p = torch.sigmoid(lg)
            p[seen_mask(g["seq"][sl], g["item"][sl])] = 0.0
            out.append(p.cpu())
    p = torch.cat(out).numpy()
    df = pd.DataFrame({"ID": g["ID"], "Task2&3": p})
    df.to_csv(f"{BASE}/outputs/submission/submission.csv", index=False)
    print("submission.csv :", len(p), "lignes")
