import sys, json, os, time, gc
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
sys.path.append("/content/drive/MyDrive/MM_CTR_Challenge/source")
from model import *

BASE = "/content/drive/MyDrive/MM_CTR_Challenge"
DATA = "/content/data"
dev = "cuda"

def predict(model, x, bs=8192):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(x["item"]), bs):
            sl = slice(i, i + bs)
            lg = model(x["seq"][sl], x["item"][sl]).float()
            seen = seen_mask(x["seq"][sl], x["item"][sl])
            out.append(lg - 30.0 * seen.float())
    model.train()
    return torch.cat(out)

def val_auc(model, va):
    lg = predict(model, va)
    return roc_auc_score(va["label"].cpu().numpy(), lg.cpu().numpy())

def run(tag, emb_path, col="item_emb_d128", epochs=2, batch=4096,
        lr=1e-3, wd=1e-5, drop=0.3, d=64, evals_per_epoch=4,
        patience=4, subset=1.0, beta=1.0):
    cfg = dict(tag=tag, emb_path=emb_path, col=col, epochs=epochs,
               batch=batch, lr=lr, wd=wd, drop=drop, d=d,
               subset=subset, beta=beta)
    E, T = load_item_tables(emb_path, col)
    n = E.shape[0]
    IL, IV = load_levels(n)
    total_rows = pq.ParquetFile(f"{DATA}/train.parquet").metadata.num_rows
    limit = int(total_rows * subset) if subset < 1 else None
    tr = load_split(f"{DATA}/train.parquet", dev, limit=limit)
    va = load_split(f"{DATA}/valid.parquet", dev)
    n_tags = int(T.max()) + 1
    model = DCNv2(E, T, IL, IV, n_tags, d, drop=drop).to(dev)
    del E, T
    gc.collect()

    neg_items = tr["item"][tr["label"] == 0]
    neg = torch.bincount(neg_items, minlength=n).float()
    logq = torch.log(neg + 1.0)
    logq = (logq - logq[tr["item"]].mean()) * beta

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    N = len(tr["label"])
    spe = N // batch
    total = spe * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: max(0.05, 1 - s / total))
    scaler = torch.amp.GradScaler("cuda")
    ckpt = f"{BASE}/outputs/task2/best_dcnv2_{tag}.pt"

    eval_every = max(1, spe // evals_per_epoch)
    best, bad, step, t0 = 0.0, 0, 0, time.time()
    hist = {"ep": [], "train": [], "auc": []}
    runl = []
    stop = False
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=dev)
        for i in range(spe):
            idx = perm[i * batch:(i + 1) * batch]
            yb = tr["label"][idx]
            ib = tr["item"][idx]
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(tr["seq"][idx], ib)
            loss = F.binary_cross_entropy_with_logits(
                lg.float() - logq[ib], yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            runl.append(loss.item())
            step += 1
            if step % eval_every == 0:
                auc = val_auc(model, va)
                hist["ep"].append(step / spe)
                hist["train"].append(float(np.mean(runl)))
                hist["auc"].append(auc)
                runl = []
                print(f"ep {step/spe:.2f} | train_loss={hist['train'][-1]:.4f}"
                      f" | val_AUC={auc:.4f} | {time.time()-t0:.0f}s")
                if auc > best:
                    best, bad = auc, 0
                    torch.save(model.state_dict(), ckpt)
                else:
                    bad += 1
                    if bad >= patience:
                        stop = True
                        break
        if stop:
            break

    cfg.update(best_val_auc=best, n_tags=n_tags)
    with open(f"{BASE}/outputs/task2/training_config_{tag}.json", "w") as fh:
        json.dump(cfg, fh, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist["ep"], hist["train"])
    ax[0].set_xlabel("époque")
    ax[0].set_ylabel("train loss")
    ax[1].plot(hist["ep"], hist["auc"])
    ax[1].set_xlabel("époque")
    ax[1].set_ylabel("val AUC")
    fig.savefig(f"{BASE}/figures/loss_{tag}.png", dpi=120)

    model.load_state_dict(torch.load(ckpt))
    lg = predict(model, va).cpu().numpy()
    fpr, tpr, _ = roc_curve(va["label"].cpu().numpy(), lg)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={best:.4f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.legend()
    plt.savefig(f"{BASE}/figures/roc_{tag}.png", dpi=120)
    plt.close("all")

    f = f"{BASE}/outputs/comparison/results.csv"
    row = pd.DataFrame([{"tag": tag, "emb_path": emb_path, "col": col,
                         "best_val_auc": best, "beta": beta,
                         "subset": subset}])
    if os.path.exists(f):
        row = pd.concat([pd.read_csv(f), row])
    row.to_csv(f, index=False)
    print("Meilleure val_AUC :", best)

    del tr, va, model, opt, sched, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return best
