"""Native 1:1 TruFor IML fine-tuning on Fold 0 (zero resize)."""
from __future__ import annotations
import argparse, copy, json, os, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import dataset as D
from datasets.native_1to1 import Native1to1Patches
from losses.metric_aligned import MetricAlignedSegLoss
from models.iml_pretrained import TruForIML
from metrics_and_loss import rle_decode, compute_image_metrics

DEFAULT_OUT = ROOT / "outputs/phase4_iml_native1to1/fold0"


def set_requires(model, prefixes, value):
    for n, p in model.named_parameters():
        if any(n.startswith(pref) for pref in prefixes):
            p.requires_grad = value


def param_groups(model):
    groups = {"noiseprint": [], "encoder": [], "head": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("net.dncnn."):
            groups["noiseprint"].append((n, p))
        elif n.startswith("net.backbone."):
            groups["encoder"].append((n, p))
        else:
            groups["head"].append((n, p))
    return groups


def no_decay(name):
    return any(k in name for k in ("bias", "norm", "bn", "ln"))


def make_optimizer(model, lrs):
    pgroups = param_groups(model)
    out = []
    for key, lr in lrs.items():
        decay = [p for n, p in pgroups[key] if not no_decay(n)]
        nod = [p for n, p in pgroups[key] if no_decay(n)]
        if decay: out.append({"params": decay, "lr": lr, "initial_lr": lr, "weight_decay": 1e-4 if key == "noiseprint" else 1e-2})
        if nod: out.append({"params": nod, "lr": lr, "initial_lr": lr, "weight_decay": 0.0})
    return torch.optim.AdamW(out, betas=(0.9, 0.999))


def lr_scale(step, total, warmup):
    if step < warmup:
        return max(1e-6, step / max(1, warmup))
    prog = (step - warmup) / max(1, total - warmup)
    return 1e-6 + 0.5 * (1.0 - 1e-6) * (1.0 + np.cos(np.pi * min(1.0, prog)))


def ema_update(ema_state, model, decay):
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                ema_state[k] = v.detach().clone()


def validate_subset(model, ids, meta, paths, crop, n=250, seed=42):
    rng = np.random.default_rng(seed)
    sel = list(ids)
    if len(sel) > n:
        sel = [sel[i] for i in rng.choice(len(sel), n, replace=False)]
    model.eval()
    scores = []
    for rid in sel:
        h, w, ann = meta[rid]
        bgr = cv2.imread(str(paths["train_images"] / f"{rid}.webp"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt = rle_decode(ann, (h, w)).astype(bool)
        prob = model.predict_native(rgb, tile_size=crop, overlap=0.25, batch_size=2)
        best = 0.0
        for t in np.arange(0.10, 0.901, 0.05):
            m = compute_image_metrics(prob > t, gt)
            best = max(best, float(m["official_score"]))
        scores.append(best)
    model.train()
    return float(np.mean(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--crop_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--patches_per_image", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit_train", type=int, default=0)
    ap.add_argument("--limit_val", type=int, default=0)
    ap.add_argument("--split_csv", default="splits/folds.csv")
    ap.add_argument("--output_dir", default="outputs/phase4_iml_native1to1/fold0")
    ap.add_argument("--edge_prob", type=float, default=0.50)
    ap.add_argument("--fg_prob", type=float, default=0.25)
    ap.add_argument("--lovasz_start_epoch", type=int, default=3)
    args = ap.parse_args()
    out_dir = ROOT / args.output_dir; out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = pd.read_csv(ROOT / args.split_csv, dtype={"ID": str}); split["ID"] = split["ID"].str.zfill(6)
    meta = D.meta_lookup(D.load_train_meta()); paths = D.dataset_paths()
    train_ids = split.loc[split.fold != args.fold, "ID"].tolist()
    val_ids = split.loc[split.fold == args.fold, "ID"].tolist()
    if args.limit_train: train_ids = train_ids[:args.limit_train]
    if args.limit_val: val_ids = val_ids[:args.limit_val]
    ds = Native1to1Patches(train_ids, meta, paths["train_images"], crop_size=args.crop_size,
                           patches_per_image=args.patches_per_image, train=True, seed=args.seed,
                           edge_prob=args.edge_prob, fg_prob=args.fg_prob)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        pin_memory=True, drop_last=True, persistent_workers=args.num_workers > 0)
    model = TruForIML(device=device)
    model.net.cfg.defrost(); model.net.cfg.FIX_MODULES = []; model.net.cfg.freeze()
    for p in model.parameters(): p.requires_grad = True
    # freeze Noiseprint++ for first 2 epochs
    set_requires(model, ["net.dncnn."], False)
    criterion = MetricAlignedSegLoss(reduction="sample", bce_weight=0.4, bce_pos_weight=1.0,
                                     tversky_weight=0.6, tversky_alpha=0.45, tversky_beta=0.55,
                                     lovasz_weight=0.25, lovasz_start_epoch=args.lovasz_start_epoch)
    lrs = {"noiseprint": 1e-5, "encoder": 3e-5, "head": 1.5e-4}
    opt = make_optimizer(model, lrs)
    steps_per_epoch = max(1, len(loader) // args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    warmup = steps_per_epoch
    ema_state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    best_score = -1.0; best_epoch = 0; step = 0
    log_path = out_dir / "train.log"
    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f: f.write(msg + "\n")
    log(f"[iml] train={len(train_ids)} val={len(val_ids)} crop={args.crop_size} bs={args.batch_size} accum={args.grad_accum} patches={args.patches_per_image}")
    for epoch in range(args.epochs):
        t0 = time.time()
        if epoch == 2:
            set_requires(model, ["net.dncnn."], True)
            opt = make_optimizer(model, lrs)
            log("[iml] unfroze Noiseprint++ at epoch 3")
        criterion.set_epoch(epoch)
        model.train(); opt.zero_grad(set_to_none=True)
        run_loss = 0.0; n = 0
        for i, batch in enumerate(loader):
            imgs = batch["image"].to(device); masks = batch["mask"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(imgs)
                loss = criterion(logits, masks)
            (loss / args.grad_accum).backward()
            run_loss += float(loss.detach()); n += 1
            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scale = lr_scale(step, total_steps, warmup)
                for g in opt.param_groups:
                    g["lr"] = g["initial_lr"] * scale
                opt.step(); opt.zero_grad(set_to_none=True); step += 1
                ema_update(ema_state, model, 0.999)
                if step % 25 == 0:
                    log(f"[iml] ep{epoch+1}/{args.epochs} step {step}/{total_steps} loss={run_loss/max(1,n):.4f}")
                    run_loss = 0.0; n = 0
        if (epoch + 1) % 3 == 0 or epoch >= args.epochs - 2:
            score = validate_subset(model, val_ids, meta, paths, args.crop_size)
            log(f"[iml][val] ep{epoch+1} subset_score={score:.5f} time={time.time()-t0:.0f}s")
            if score > best_score:
                best_score = score; best_epoch = epoch + 1
                torch.save({"model": model.state_dict(), "ema": ema_state, "best_score": best_score,
                            "best_epoch": best_epoch, "crop_size": args.crop_size,
                            "patch_train": True}, out_dir / "best.pt")
                log(f"[iml] saved best.pt score={best_score:.5f} ep{best_epoch}")
        torch.save({"model": model.state_dict(), "ema": ema_state, "epoch": epoch,
                    "best_score": best_score, "crop_size": args.crop_size}, out_dir / "last.pt")
    (out_dir / "metrics.json").write_text(json.dumps({"best_score": best_score, "best_epoch": best_epoch,
                                                   "crop_size": args.crop_size, "epochs": args.epochs}, indent=2), encoding="utf-8")
    log(f"[iml] done best_score={best_score:.5f}")


if __name__ == "__main__":
    main()
