"""CPU-only CV-LB gap audit. Read-only outside outputs/audit_cv_lb_gap/."""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("USE_HUB_KERNELS", "0")

import argparse, json, sys, time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import dataset as D
import train
import infer_and_submit as INF
from metrics_and_loss import rle_decode, rle_encode

AUDIT_DIR = PROJECT_ROOT / "outputs" / "audit_cv_lb_gap"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)
W_CONV, W_SEG, THRESH = 0.4, 0.6, 0.45
OOF_TARGET = 0.8538732979892104
GLOBAL_META = {}
GLOBAL_PATHS = {}


def independent_rle_decode(rle, h, w, order="F"):
    out = np.zeros(h * w, dtype=np.uint8)
    s = str(rle).strip()
    if s:
        toks = s.split()
        if len(toks) % 2:
            raise ValueError("odd token count")
        for i in range(0, len(toks), 2):
            start = int(toks[i]) - 1
            length = int(toks[i + 1])
            if start < 0 or length <= 0 or start + length > h * w:
                raise ValueError("RLE out of range")
            out[start:start + length] = 1
    return out.reshape((h, w), order=order)


def independent_rle_encode(mask, order="F"):
    flat = np.asarray(mask).ravel(order=order).astype(np.uint8)
    runs = []
    i, n = 0, flat.size
    while i < n:
        if flat[i]:
            j = i
            while j < n and flat[j]:
                j += 1
            runs.append(f"{i + 1} {j - i}")
            i = j
        else:
            i += 1
    return " ".join(runs)


def load_split():
    df = pd.read_csv(D.SPLIT_CSV, dtype={"ID": str})
    df["ID"] = df["ID"].str.zfill(6)
    return df


def phash64(gray32):
    d = cv2.dct(gray32.astype(np.float32))
    low = d[:8, :8].copy()
    low[0, 0] = 0.0
    med = float(np.median(low[1:].flatten() if low[1:].size else low.flatten()))
    val = 0
    for bit in (low.flatten() >= med).astype(np.uint8):
        val = (val << 1) | int(bit)
    return val


def dhash64(gray):
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    val = 0
    for bit in (small[:, 1:] > small[:, :-1]).flatten().astype(np.uint8):
        val = (val << 1) | int(bit)
    return val


def embed16(gray):
    v = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def hamming(a, b):
    try:
        return np.bitwise_count(np.bitwise_xor(a[:, None], b[None, :]))
    except AttributeError:
        lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        x = np.bitwise_xor(a[:, None], b[None, :]).view(np.uint8)
        return lut[x].reshape(a.size, b.size, 8).sum(axis=2)


class UF:
    def __init__(self, n):
        self.p = list(range(n)); self.sz = [1] * n
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return
        if self.sz[ra] < self.sz[rb]: ra, rb = rb, ra
        self.p[rb] = ra; self.sz[ra] += self.sz[rb]


def exif_orientation(im):
    try:
        ex = im.getexif()
        return int(ex.get(274, 0)) if ex is not None else 0
    except Exception:
        return 0


def read_meta():
    return D.meta_lookup(D.load_train_meta())


def stage_static():
    files = {n: (PROJECT_ROOT / n).read_text(encoding="utf-8") for n in
             ("train.py", "dataset.py", "infer_and_submit.py", "metrics_and_loss.py")}
    checks = {
        "oof_and_test_share_predict_tta": ("predict_tta_to_dir" in files["train.py"] and
                                           "predict_tta_to_dir" in files["infer_and_submit.py"]),
        "cv2_imread": "cv2.imread" in files["dataset.py"],
        "bgr_to_rgb": "COLOR_BGR2RGB" in files["dataset.py"],
        "no_exif_transpose": all("exif_transpose" not in files[n] for n in files),
        "shared_D4_VIEWS": ("D4_VIEWS" in files["train.py"] and "D4_VIEWS" in files["infer_and_submit.py"]),
        "sigmoid_then_inverse": "tta_inverse(torch.sigmoid" in files["train.py"],
        "checkpoint_model_key": 'ckpt.get("model")' in files["infer_and_submit.py"],
        "prob_space_fusion": "w * p" in files["infer_and_submit.py"],
        "strict_gt_threshold": "p > float(threshold)" in files["metrics_and_loss.py"],
    }
    return {"checks": checks, "all_ok": bool(all(checks.values()))}


def stage_meta(split, paths, meta):
    rows = []
    test_df = D.load_test_meta()
    sets = [("train", split["ID"].tolist(), paths["train_images"]),
            ("test", [str(x).zfill(6) for x in test_df["ID"].tolist()], paths["test_images"])]
    total = sum(len(ids) for _, ids, _ in sets); count = 0; t0 = time.time()
    for split_name, ids, img_dir in sets:
        for rid in ids:
            p = img_dir / f"{rid}.webp"
            if not p.exists(): continue
            fsize = p.stat().st_size
            with Image.open(p) as im:
                pil_w, pil_h = im.size; fmt, mode, exif = im.format, im.mode, exif_orientation(im)
                try: nq = len(im.quantization) if getattr(im, "quantization", None) else 0
                except Exception: nq = 0
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None: continue
            h, w = img.shape[:2]; gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
            hf = small.astype(np.float32) - cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32)
            b, g, r = (img[:, :, i].astype(np.float32) for i in range(3))
            rows.append({"split": split_name, "ID": rid, "path": str(p), "format": fmt, "mode": mode,
                         "exif_orientation": exif, "H": h, "W": w, "file_kb": fsize / 1024.0,
                         "kb_per_mp": (fsize / 1024.0) / max(1.0, (h * w) / 1e6), "q_planes": nq,
                         "mean_r": float(r.mean()), "mean_g": float(g.mean()), "mean_b": float(b.mean()),
                         "std_gray": float(gray.std()),
                         "lap_var": float(cv2.Laplacian(small, cv2.CV_64F).var()),
                         "hf_std": float(hf.std()),
                         "phash": phash64(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)),
                         "dhash": dhash64(gray), "embed": embed16(gray).tolist()})
            count += 1
            if count % 250 == 0: print(f"  [meta] {count}/{total} ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows); df.to_csv(AUDIT_DIR / "image_stats.csv", index=False)
    print(f"[meta] saved image_stats.csv ({len(df)} rows, {time.time()-t0:.0f}s)")
    return df


def summarize_meta(df):
    out = {}; q = lambda a, p: float(np.percentile(a, p))
    for name in ("train", "test"):
        s = df[df.split == name]
        out[name] = {"n": int(len(s)),
                     "exif": {str(k): int(v) for k, v in sorted(Counter(s.exif_orientation).items())},
                     "format": {str(k): int(v) for k, v in Counter(s["format"]).items()},
                     "mode": {str(k): int(v) for k, v in Counter(s["mode"]).items()},
                     "H": {k: q(s.H, p) for k, p in (("min",0),("p10",10),("p50",50),("p90",90),("max",100))},
                     "W": {k: q(s.W, p) for k, p in (("min",0),("p10",10),("p50",50),("p90",90),("max",100))},
                     "mp": {k: q((s.H*s.W)/1e6, p) for k, p in (("min",0),("p10",10),("p50",50),("p90",90),("max",100))},
                     "aspect": {k: q(s.W/s.H, p) for k, p in (("min",0),("p10",10),("p50",50),("p90",90),("max",100))},
                     "kb_per_mp": {k: q(s.kb_per_mp, p) for k, p in (("p10",10),("p50",50),("p90",90))},
                     "lap_var": {k: q(s.lap_var, p) for k, p in (("p10",10),("p50",50),("p90",90))},
                     "hf_std": {k: q(s.hf_std, p) for k, p in (("p10",10),("p50",50),("p90",90))},
                     "gt1500": float(((s.H>1500)|(s.W>1500)).mean()),
                     "gt2500": float(((s.H>2500)|(s.W>2500)).mean())}
    out["non1_exif_train"] = int(((df.split=="train") & (~df.exif_orientation.isin([0,1]))).sum())
    out["non1_exif_test"] = int(((df.split=="test") & (~df.exif_orientation.isin([0,1]))).sum())
    return out


def stage_leak(split, df):
    tr = df[df.split=="train"].set_index("ID"); te = df[df.split=="test"].set_index("ID")
    f0 = split.loc[split.fold==0,"ID"].tolist(); f1 = split.loc[split.fold==1,"ID"].tolist()
    def A(ids, col):
        if col == "embed":
            return np.array([np.fromstring(str(tr.loc[i, col]).strip("[]"), sep=",") for i in ids], dtype=np.float32)
        return np.array([int(tr.loc[i, col]) for i in ids], dtype=np.uint64)
    p0,p1 = A(f0,"phash"), A(f1,"phash"); d0,d1 = A(f0,"dhash"), A(f1,"dhash")
    e0,e1 = A(f0,"embed"), A(f1,"embed")
    dist = np.minimum(hamming(p0,p1), hamming(d0,d1)); cos = e0 @ e1.T
    res = {"pairs": {f"le_{t}": int((dist<=t).sum()) for t in (5,8,10,12)},
           "pairs_cos98": int((cos>=0.98).sum())}
    uf = UF(len(f0)+len(f1)); ii,jj = np.nonzero((dist<=10)|(cos>=0.98))
    for a,b in zip(ii.tolist(), jj.tolist()): uf.union(a, len(f0)+b)
    comp=defaultdict(lambda:[0,0])
    for i in range(len(f0)): comp[uf.find(i)][0]+=1
    for j in range(len(f1)): comp[uf.find(len(f0)+j)][1]+=1
    mixed=[v for v in comp.values() if v[0] and v[1]]
    res["leak"]={"mixed_groups":len(mixed),
                 "fold0_leak_ratio":float(sum(v[0] for v in mixed)/max(1,len(f0))),
                 "fold1_leak_ratio":float(sum(v[1] for v in mixed)/max(1,len(f1))),
                 "fold0_leak_samples":int(sum(v[0] for v in mixed)),
                 "fold1_leak_samples":int(sum(v[1] for v in mixed))}
    tr_ids=f0+f1
    tp=np.array([int(tr.loc[i,"phash"]) for i in tr_ids],dtype=np.uint64)
    td=np.array([int(tr.loc[i,"dhash"]) for i in tr_ids],dtype=np.uint64)
    te_ids=te.index.tolist()
    qp=np.array([int(te.loc[i,"phash"]) for i in te_ids],dtype=np.uint64)
    qd=np.array([int(te.loc[i,"dhash"]) for i in te_ids],dtype=np.uint64)
    qe=np.array([np.fromstring(str(te.loc[i,"embed"]).strip("[]"),sep=",") for i in te_ids],dtype=np.float32)
    tdist=np.minimum(hamming(tp,qp), hamming(td,qd))
    tcos=np.array([np.fromstring(str(tr.loc[i,"embed"]).strip("[]"),sep=",") for i in tr_ids],dtype=np.float32) @ qe.T
    res["train_test"]={f"le_{t}": int((tdist<=t).sum()) for t in (5,8,10,12)}
    res["train_test"]["cos98"]=int((tcos>=0.98).sum()); res["train_test"]["min_dist"]=int(tdist.min())
    order=np.argsort(dist,axis=None)[:12]; top=[]
    for flat in order:
        a,b=np.unravel_index(flat,dist.shape)
        top.append({"id0":f0[int(a)],"id1":f1[int(b)],"hamming":int(dist[a,b]),"cosine":float(cos[a,b])})
    res["top_pairs"]=top; make_leak_montage(top); return res


def make_leak_montage(top):
    cell=300; rows=[]
    for pair in top:
        panels=[]
        for rid,tag in ((pair["id0"],"Fold0"),(pair["id1"],"Fold1")):
            h,w,ann=GLOBAL_META[rid]
            img=cv2.imread(str(GLOBAL_PATHS["train_images"]/f"{rid}.webp"))
            gt=rle_decode(ann,(h,w)).astype(np.uint8)
            sm=cv2.resize(img,(cell,cell)); gs=cv2.resize(gt,(cell,cell),interpolation=cv2.INTER_NEAREST)
            cnts,_=cv2.findContours(gs,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(sm,cnts,-1,(0,255,0),2)
            cv2.putText(sm,f"{tag} {rid}",(5,18),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,255,0),1)
            panels.append(sm)
        row=np.hstack(panels)
        cv2.putText(row,f"h={pair['hamming']} cos={pair['cosine']:.4f}",(5,row.shape[0]-6),
                    cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,255,255),1)
        rows.append(row)
    if rows: cv2.imwrite(str(AUDIT_DIR/"leakage_top12_pairs.png"), np.vstack(rows))


def stage_roundtrip(split, meta):
    ids=split.loc[split.fold.isin([0,1]),"ID"].tolist(); rows=[]; ious=[]; recs=[]; errors=0; t0=time.time()
    for n,rid in enumerate(ids,1):
        h,w,ann=meta[rid]; fold=int(split.loc[split.ID==rid,"fold"].iloc[0])
        pc=np.load(PROJECT_ROOT/"outputs"/f"convnext_base_fold{fold}"/"oof"/f"{rid}.npy").astype(np.float32)
        ps=np.load(PROJECT_ROOT/"outputs"/f"segformer_b4_fold{fold}"/"oof"/f"{rid}.npy").astype(np.float32)
        pred=((W_CONV*pc+W_SEG*ps)>THRESH).astype(np.uint8); enc=rle_encode(pred)
        rows.append({"ID":rid,"Predicted":enc})
        dec=independent_rle_decode(enc,h,w); gt=independent_rle_decode(ann,h,w)
        inter=int(np.logical_and(dec,gt).sum()); psum=int(dec.sum()); gsum=int(gt.sum()); union=psum+gsum-inter
        ious.append(1.0 if union==0 else inter/union)
        recs.append((1.0 if psum==0 else 0.0) if gsum==0 else inter/gsum)
        if enc.strip() and sum(int(x) for x in enc.split()[1::2])!=psum: errors+=1
        if n%250==0: print(f"  [roundtrip] {n}/{len(ids)} ({time.time()-t0:.0f}s)",flush=True)
    pd.DataFrame(rows).to_csv(AUDIT_DIR/"oof_roundtrip.csv",index=False)
    score=0.7*float(np.mean(ious))+0.3*float(np.mean(recs))
    return {"n":len(ids),"score":score,"target":OOF_TARGET,"abs_error":abs(score-OOF_TARGET),
            "mean_iou":float(np.mean(ious)),"mean_recall":float(np.mean(recs)),
            "rle_len_errors":errors,"csv":str(AUDIT_DIR/"oof_roundtrip.csv")}


def stage_infer(split, df, paths, meta):
    f0=split.loc[split.fold==0,"ID"].tolist(); s=df[(df.split=="train")&df.ID.isin(f0)].copy(); picks=[]
    def pick(mask=None,col=None,asc=False):
        x=s if mask is None else s[mask]
        if len(x)==0: return None
        x=x.sort_values(col,ascending=asc) if col else x
        for rid in x.ID.tolist():
            if rid not in picks: return rid
    for rid in (pick(s.W>s.H*1.2),pick(s.H>s.W*1.2),pick(None,"H",False),pick(None,"file_kb",True),
                pick(s.W>1800),pick(None,"lap_var",False),
                pick(s.exif_orientation>1) if (s.exif_orientation>1).any() else None,
                pick(None,"hf_std",False)):
        if rid and rid not in picks: picks.append(rid)
    for rid in f0:
        if len(picks)>=8: break
        if rid not in picks: picks.append(rid)
    picks=picks[:8]; print("[infer] IDs:",picks)
    ds=D.SegDataset(picks,meta,paths["train_images"],paths["train_masks"],train_aug=False)
    loader=D.make_loader(ds,batch_size=2,shuffle=False,num_workers=0)
    out={}
    for arch in ("convnext_base","segformer_b4"):
        ckpt=torch.load(PROJECT_ROOT/"outputs"/f"{arch}_fold0"/"best.pt",map_location="cpu",weights_only=False)
        model=train.build_model(arch,pretrained=False); model.load_state_dict(ckpt["model"])
        tmp=AUDIT_DIR/"cpu_tta_tmp"/arch; tmp.mkdir(parents=True,exist_ok=True)
        train.predict_tta_to_dir(model,loader,torch.device("cpu"),tmp)
        for rid in picks:
            new=np.load(tmp/f"{rid}.npy").astype(np.float32)
            old=np.load(PROJECT_ROOT/"outputs"/f"{arch}_fold0"/"oof"/f"{rid}.npy").astype(np.float32)
            out[f"{arch}/{rid}"]={"max_abs_diff":float(np.max(np.abs(new-old))),
                                  "mean_abs_diff":float(np.mean(np.abs(new-old)))}
        del model
    return {"ids":picks,"compare":out,"max_abs_diff":max(v["max_abs_diff"] for v in out.values())}


def stage_test(split, df, paths, meta):
    sub=pd.read_csv(PROJECT_ROOT/"outputs"/"sub_round1_ensemble.csv",dtype={"ID":str},keep_default_na=False)
    test_df=D.load_test_meta(); id2hw={str(r.ID).zfill(6):(int(r.height),int(r.width)) for r in test_df.itertuples(index=False)}
    tstats=df[df.split=="test"].set_index("ID"); rows=[]
    for r in sub.itertuples(index=False):
        rid=str(r.ID); h,w=id2hw[rid]; m=rle_decode(r.Predicted,(h,w)).astype(np.uint8)
        n,_,_,_=cv2.connectedComponentsWithStats(m,connectivity=8)
        border=int(m.any() and (m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any()))
        rows.append({"ID":rid,"H":h,"W":w,"area":float(m.mean()),"pixels":int(m.sum()),
                     "components":int(n-1),"empty":bool(m.sum()==0),"border":bool(border),
                     "exif":int(tstats.loc[rid,"exif_orientation"]) if rid in tstats.index else 0,
                     "format":str(tstats.loc[rid,"format"]) if rid in tstats.index else ""})
    ms=pd.DataFrame(rows); ms.to_csv(AUDIT_DIR/"test_mask_stats.csv",index=False)
    empty_ids=ms.loc[ms["empty"],"ID"].tolist(); nonempty=ms[~ms["empty"]].sort_values("area")
    picks=[]
    for g in (empty_ids, nonempty.head(10).ID.tolist(), ms[(ms.H>1500)|(ms.W>1500)].head(4).ID.tolist(),
              ms[ms.exif>1].head(4).ID.tolist(), nonempty.iloc[len(nonempty)//2:len(nonempty)//2+4].ID.tolist()):
        for rid in g:
            if rid not in picks: picks.append(rid)
    picks=picks[:24]; print(f"[test] picks {len(picks)}, empty {len(empty_ids)}")
    conv_sum={rid:None for rid in picks}; seg_sum={rid:None for rid in picks}
    for arch in ("convnext_base","segformer_b4"):
        for fold in (0,1):
            ckpt=torch.load(PROJECT_ROOT/"outputs"/f"{arch}_fold{fold}"/"best.pt",map_location="cpu",weights_only=False)
            model=train.build_model(arch,pretrained=False); model.load_state_dict(ckpt["model"]); model.eval()
            for rid in picks:
                h,w=id2hw[rid]; bgr=cv2.imread(str(paths["test_images"]/f"{rid}.webp"))
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                img_p,_,(rh,rw)=D.preprocess_pair(rgb,None,max_size=768)
                x=img_p.astype(np.float32)/255.0; x=(x-D.IMAGENET_MEAN)/D.IMAGENET_STD
                x=torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1)))[None]
                with torch.no_grad(): prob=torch.sigmoid(model(x).float())[0,0].numpy()
                full=D.unpad_and_resize(prob,{"orig_h":h,"orig_w":w,"resized_h":rh,"resized_w":rw})
                tgt=conv_sum if arch=="convnext_base" else seg_sum
                tgt[rid]=full if tgt[rid] is None else tgt[rid]+full
            del model
    sample=[]; probs={}
    for rid in picks:
        h,w=id2hw[rid]; pc=conv_sum[rid]/2.0; ps=seg_sum[rid]/2.0
        prob=W_CONV*pc+W_SEG*ps; probs[rid]=prob
        row=ms[ms.ID==rid].iloc[0]
        sample.append({"ID":rid,"H":h,"W":w,"exif":int(row.exif),"format":row.format,
                       "pred_area":float(row.area),"max_prob":float(prob.max()),
                       "p99_prob":float(np.percentile(prob,99)),"mean_prob":float(prob.mean())})
    np.savez_compressed(AUDIT_DIR/"cpu_sample_probs.npz",**{rid:probs[rid].astype(np.float16) for rid in picks})
    pd.DataFrame(sample).to_csv(AUDIT_DIR/"test_sample_confidence.csv",index=False)
    make_test_montages(sub,id2hw,probs,ms,paths)
    return {"mask_summary":{"n":len(ms),"empty":int(ms["empty"].sum()),
                            "area_p10":float(np.percentile(ms.area,10)),"area_p50":float(np.percentile(ms.area,50)),
                            "area_p90":float(np.percentile(ms.area,90)),
                            "components_p50":float(np.percentile(ms.components,50)),
                            "components_p90":float(np.percentile(ms.components,90)),
                            "border_ratio":float(ms.border.mean()),"exif_non1":int((ms.exif>1).sum())},
            "sample":sample,"empty_ids":empty_ids,"picks":picks,
            "sample_npz":str(AUDIT_DIR/"cpu_sample_probs.npz")}


def make_test_montages(sub,id2hw,probs,ms,paths):
    groups=[("test_inspect_low_conf.png",ms.loc[ms["empty"],"ID"].tolist()+ms[~ms["empty"]].sort_values("area").head(10).ID.tolist()),
            ("test_inspect_sample.png",ms[(ms.H>1500)|(ms.W>1500)].head(4).ID.tolist()+ms[ms.exif>1].head(4).ID.tolist())]
    sub_map={r.ID:r.Predicted for r in sub.itertuples(index=False)}; stat_map=ms.set_index("ID")
    for fname,ids in groups:
        ids=ids[:16]
        if not ids: continue
        cell=220; rows=[]
        for rid in ids:
            h,w=id2hw[rid]; img=cv2.imread(str(paths["test_images"]/f"{rid}.webp"))
            img_s=cv2.resize(img,(cell,cell)); m=rle_decode(sub_map[rid],(h,w)).astype(np.uint8)
            m_s=cv2.resize(m,(cell,cell),interpolation=cv2.INTER_NEAREST)
            prob=probs.get(rid)
            if prob is not None:
                heat=cv2.applyColorMap(np.clip(cv2.resize(prob,(cell,cell))*255,0,255).astype(np.uint8),cv2.COLORMAP_JET)
                mx=float(prob.max())
            else:
                heat=np.zeros((cell,cell,3),np.uint8); mx=float("nan")
            red=img_s.copy(); red[m_s>0]=(0.5*red[m_s>0]+0.5*np.array([0,0,255])).astype(np.uint8)
            panel=np.hstack([img_s,heat,cv2.cvtColor(m_s*255,cv2.COLOR_GRAY2BGR),red])
            row=stat_map.loc[rid]
            cv2.putText(panel,f"{rid} {w}x{h} exif={int(row.exif)} {row.format} area={row.area*100:.2f}% maxp={mx:.3f}",
                        (4,16),cv2.FONT_HERSHEY_SIMPLEX,0.38,(0,255,255),1)
            rows.append(panel)
        cv2.imwrite(str(AUDIT_DIR/fname),np.vstack(rows))


def write_report(stages):
    lines=["# CV-LB Gap Audit",""]
    if "static" in stages: lines += ["## 1. Static code comparison","~~~json",json.dumps(stages["static"],indent=2),"~~~",""]
    if "meta" in stages: lines += ["## 2. Train vs Test metadata","~~~json",json.dumps(stages["meta"],indent=2),"~~~",""]
    if "leak" in stages: lines += ["## 3. Near-duplicate / leakage","~~~json",json.dumps(stages["leak"],indent=2),"~~~",""]
    if "roundtrip" in stages:
        r=stages["roundtrip"]; lines += ["## 4. OOF RLE round-trip",
            f"- score={r['score']:.6f}, target={r['target']:.6f}, abs_error={r['abs_error']:.2e}",
            f"- rows={r['n']}, rle_len_errors={r['rle_len_errors']}",""]
    if "infer" in stages: lines += ["## 5. CPU 8-view TTA vs stored OOF",
        f"- max_abs_diff={stages['infer']['max_abs_diff']:.4g}","- ids="+str(stages['infer']['ids']),""]
    if "test" in stages: lines += ["## 6. Test confidence sample",f"- mask summary: {stages['test']['mask_summary']}",
        f"- sample csv: {AUDIT_DIR/'test_sample_confidence.csv'}",""]
    (AUDIT_DIR/"audit_report.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--stage",default="all",
        choices=["all","static","meta","leak","roundtrip","infer","test"]); args=ap.parse_args()
    global GLOBAL_META,GLOBAL_PATHS
    split=load_split(); paths=D.dataset_paths(); meta=read_meta(); GLOBAL_META,GLOBAL_PATHS=meta,paths
    stages={}; stats_path=AUDIT_DIR/"image_stats.csv"
    if args.stage in ("all","static"):
        stages["static"]=stage_static(); print("[static]",stages["static"]["all_ok"])
    if args.stage in ("all","meta","leak","infer","test"):
        if stats_path.exists():
            df=pd.read_csv(stats_path,dtype={"ID":str}); df["ID"]=df["ID"].str.zfill(6)
        else:
            df=stage_meta(split,paths,meta)
    else: df=None
    if args.stage in ("all","meta"):
        stages["meta"]=summarize_meta(df); print("[meta] non1 exif",stages["meta"]["non1_exif_train"],stages["meta"]["non1_exif_test"])
    if args.stage in ("all","leak"):
        stages["leak"]=stage_leak(split,df); print("[leak]",stages["leak"]["pairs"],stages["leak"]["leak"])
    if args.stage in ("all","roundtrip"):
        stages["roundtrip"]=stage_roundtrip(split,meta); print("[roundtrip]",stages["roundtrip"])
    if args.stage in ("all","infer"):
        stages["infer"]=stage_infer(split,df,paths,meta); print("[infer] maxdiff",stages["infer"]["max_abs_diff"])
    if args.stage in ("all","test"):
        stages["test"]=stage_test(split,df,paths,meta); print("[test]",stages["test"]["mask_summary"])
    write_report(stages)
    (AUDIT_DIR/"audit_summary.json").write_text(json.dumps({"stages":stages,"audit_dir":str(AUDIT_DIR)},indent=2,default=str),encoding="utf-8")
    print("WROTE",AUDIT_DIR/"audit_report.md")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
