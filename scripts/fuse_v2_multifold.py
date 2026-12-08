"""Exact full-OOF 2-fold fusion calibration (CPU, no subset)."""
from __future__ import annotations
import os,sys,json,csv,math,argparse
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.path.insert(0,'D:/projects/AIGC_Detection_Project')
from pathlib import Path
import numpy as np,pandas as pd
import dataset as D
from metrics_and_loss import rle_decode,rle_encode,compute_image_metrics
ROOT=Path('D:/projects/AIGC_Detection_Project')
WEIGHTS=[0.20,0.25,0.30,0.35,0.40,0.45,0.50]
THRS=np.round(np.arange(0.38,0.5401,0.01),2)
def logit(p):
    p=np.clip(p,1e-5,1-1e-5); return np.log(p/(1-p))
def sigmoid(x): return 1/(1+np.exp(-x))
def indep(rle,h,w):
    out=np.zeros(h*w,np.uint8); s=str(rle).strip()
    if s:
        t=s.split()
        if len(t)%2: raise ValueError
        for i in range(0,len(t),2):
            st=int(t[i])-1; ln=int(t[i+1])
            if st<0 or ln<=0 or st+ln>h*w: raise ValueError
            out[st:st+ln]=1
    return out.reshape((h,w),order='F')
def main():
    split=pd.read_csv(ROOT/'splits/folds_phash5.csv',dtype={'ID':str}); split['ID']=split['ID'].str.zfill(6)
    meta=D.meta_lookup(D.load_train_meta())
    folds=[0,1]; ids_by={k:split.loc[split.fold==k,'ID'].tolist() for k in folds}
    # accum hist per mode/weight
    modes=['prob','logit']; hist={m:{w:{'F':[],'B':[],'fg':[]} for w in WEIGHTS} for m in modes}
    for k in folds:
        for n,rid in enumerate(ids_by[k],1):
            t=np.load(ROOT/f'outputs/phase5_v2/trufor_v2_1to1/fold{k}/oof/{rid}.npy').astype(np.float32)
            g=np.load(ROOT/f'outputs/phase5_v2/global1024_seg/fold{k}/oof/{rid}.npy').astype(np.float32)
            h,ww,ann=meta[rid]; gt=rle_decode(ann,(h,ww)).astype(bool); fg=int(gt.sum())
            for m in modes:
                tl=t if m=='prob' else logit(t); gl=g if m=='prob' else logit(g)
                for w in WEIGHTS:
                    p=w*tl+(1-w)*gl
                    if m=='logit': p=sigmoid(p)
                    bins=np.clip((p*100).astype(np.int32),0,100)
                    hist[m][w]['F'].append(np.bincount(bins[gt],minlength=101)[:101])
                    hist[m][w]['B'].append(np.bincount(bins[~gt],minlength=101)[:101])
                    hist[m][w]['fg'].append(fg)
            if n%200==0: print('load',k,n,flush=True)
    n=len(ids_by[0])+len(ids_by[1]); scores={}
    for m in modes:
        for w in WEIGHTS:
            F=np.asarray(hist[m][w]['F']); B=np.asarray(hist[m][w]['B']); fg=np.asarray(hist[m][w]['fg'])
            arr=[]
            for t in THRS:
                idx=int(round(t*100)); inter=F[:,idx:].sum(1); pred=inter+B[:,idx:].sum(1); union=pred+fg-inter
                iou=np.where(union>0,inter/np.maximum(union,1),1); rec=inter/np.maximum(fg,1); arr.append(float((.7*iou+.3*rec).mean()))
            scores[(m,w)]=np.asarray(arr)
    m,w= max(scores.keys(), key=lambda k: scores[k].max()); ti=int(np.argmax(scores[(m,w)])); thr=float(THRS[ti]); best=float(scores[(m,w)][ti])
    print('best',m,w,thr,best,flush=True)
    # exact eval per fold/all/buckets
    per={}; buckets={b:[] for b in ['tiny','small','medium','large','all']}
    def fuse(t,g):
        if m=='prob': return w*t+(1-w)*g
        return sigmoid(w*logit(t)+(1-w)*logit(g))
    for k in folds:
        vals=[]
        for rid in ids_by[k]:
            t=np.load(ROOT/f'outputs/phase5_v2/trufor_v2_1to1/fold{k}/oof/{rid}.npy').astype(np.float32)
            g=np.load(ROOT/f'outputs/phase5_v2/global1024_seg/fold{k}/oof/{rid}.npy').astype(np.float32)
            h,ww,ann=meta[rid]; gt=rle_decode(ann,(h,ww)).astype(bool); mm=compute_image_metrics(fuse(t,g)>thr,gt); vals.append(mm)
            frac=float(gt.mean()); b='tiny' if frac<.02 else ('small' if frac<.10 else ('medium' if frac<.30 else 'large'))
            buckets[b].append(mm); buckets['all'].append(mm)
        per[k]={'score':float(np.mean([v['official_score'] for v in vals])),'iou':float(np.mean([v['iou'] for v in vals])),'recall':float(np.mean([v['recall'] for v in vals]))}
    btab={b:{'n':len(v),'score':float(np.mean([x['official_score'] for x in v])) if v else None,
             'iou':float(np.mean([x['iou'] for x in v])) if v else None,
             'recall':float(np.mean([x['recall'] for x in v])) if v else None} for b,v in buckets.items()}
    print('per',per,'buckets',btab,flush=True)
    # test caches mean and CSV
    test=pd.read_csv(ROOT/'AIGC Detection Dataset 2026/test.csv',dtype={'ID':str}); test['ID']=test['ID'].str.zfill(6); hw={r.ID:(int(r.height),int(r.width)) for r in test.itertuples(index=False)}
    rows=[]
    for r in test.itertuples(index=False):
        rid=str(r.ID)
        tt=np.mean([np.load(ROOT/f'outputs/test_prob_cache/v2_trufor1to1_f{k}/{rid}.npy').astype(np.float32) for k in folds],0)
        gg=np.mean([np.load(ROOT/f'outputs/test_prob_cache/v2_global1024_seg_f{k}/{rid}.npy').astype(np.float32) for k in folds],0)
        p=fuse(tt,gg); rows.append((rid,rle_encode((p>thr).astype(np.uint8))))
    path=ROOT/'outputs/sub_v2_folds0to1_fusion_calibrated.csv'
    with open(path,'w',encoding='utf-8',newline='') as f:
        wr=csv.writer(f,lineterminator='\n'); wr.writerow(['ID','Predicted']); wr.writerows(rows)
    df=pd.read_csv(path,dtype={'ID':str},keep_default_na=False); empty=0; areas=[]
    for r in df.itertuples(index=False):
        h,wid=hw[str(r.ID)]; msk=indep(r.Predicted,h,wid); empty+=int(msk.sum()==0); areas.append(float(msk.mean()))
    raw=path.read_bytes(); val={'MB':round(len(raw)/1e6,3),'lines':raw.count(b'\n')+(0 if raw.endswith(b'\n') else 1),'rows':len(df),'empty':int(empty),'area':float(np.mean(areas)),'id_order':df.ID.tolist()==test.ID.tolist()}
    print('CSV',val,flush=True)
    summary={'folds':folds,'mode':m,'w_trufor':w,'threshold':thr,'search_score':best,'per_fold':per,'buckets':btab,'csv':val,'weights':WEIGHTS,'thrs':[float(x) for x in THRS]}
    json.dump(summary,open(ROOT/'outputs/phase5_v2/calibration_f01.json','w'),indent=2)
    md=['# 2-fold exact calibration','',f'- mode={m}, w_trufor={w:.2f}, thr={thr:.2f}',f'- combined OOF={btab["all"]["score"]:.5f}','',
        '| fold | score |','|---|---|']+[f'| {k} | {v["score"]:.5f} |' for k,v in per.items()]+['',
        '| bucket | n | score |','|---|---:|---:|']+[f'| {b} | {v["n"]} | {v["score"]:.5f} |' for b,v in btab.items()]+['',
        f'- CSV: {val}']
    (ROOT/'outputs/phase5_v2/calibration_f01.md').write_text('\n'.join(md),encoding='utf-8')
if __name__=='__main__': main()
