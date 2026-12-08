import os,sys,json,csv
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.path.insert(0,'D:/projects/AIGC_Detection_Project')
from pathlib import Path
import numpy as np,pandas as pd
import dataset as D
from metrics_and_loss import rle_encode
ROOT=Path('D:/projects/AIGC_Detection_Project')
GC={k:ROOT/f'outputs/test_prob_cache/v2_global1024_seg_f{k}' for k in range(5)}
TC={k:ROOT/f'outputs/test_prob_cache/v2_trufor1to1_f{k}' for k in range(2)}
test=pd.read_csv(ROOT/'AIGC Detection Dataset 2026/test.csv',dtype={'ID':str}); test['ID']=test['ID'].str.zfill(6); ids=test.ID.tolist(); hw={r.ID:(int(r.height),int(r.width)) for r in test.itertuples(index=False)}
assert all(len(list(d.glob('*.npy')))==500 for d in list(GC.values())+list(TC.values()))
rng=np.random.default_rng(42); corr_samples={}; stats={}
for k in range(5):
    arr=[]; means=[]; stds=[]; pos=[]
    for rid in ids:
        p=np.load(GC[k]/f'{rid}.npy').astype(np.float16); means.append(float(p.mean())); stds.append(float(p.std())); pos.append(float((p>0.5).mean()))
        flat=p.ravel(); idx=rng.choice(flat.size,20000,replace=False); arr.append(flat[idx])
    stats[f'global{k}']={'mean':float(np.mean(means)),'std':float(np.mean(stds)),'gt05':float(np.mean(pos))}; corr_samples[f'global{k}']=np.asarray(arr,dtype=np.float32)
for k in range(2):
    means=[];stds=[];pos=[]
    for rid in ids:
        p=np.load(TC[k]/f'{rid}.npy').astype(np.float16); means.append(float(p.mean())); stds.append(float(p.std())); pos.append(float((p>0.5).mean()))
    stats[f'trufor{k}']={'mean':float(np.mean(means)),'std':float(np.mean(stds)),'gt05':float(np.mean(pos))}
vecs=[corr_samples[f'global{k}'].ravel() for k in range(5)]; corr=np.corrcoef(np.stack(vecs)); corr=[[float(x) for x in row] for row in corr]
print('stats',json.dumps(stats,indent=2),flush=True); print('corr',json.dumps(corr,indent=2),flush=True)
gate=True
for k in (2,3,4):
    if abs(stats[f'global{k}']['mean']-stats['global0']['mean'])/max(1e-6,stats['global0']['mean'])>0.20: gate=False
for i in range(5):
    for j in range(i+1,5):
        if corr[i][j]<0.85: gate=False
print('gate',gate,flush=True)
glob={rid:np.mean([np.load(GC[k]/f'{rid}.npy').astype(np.float32) for k in range(5)],0) for rid in ids}
tru={rid:np.mean([np.load(TC[k]/f'{rid}.npy').astype(np.float32) for k in range(2)],0) for rid in ids}
prob={rid:0.40*tru[rid]+0.60*glob[rid] for rid in ids}; thr=0.41
path=ROOT/'outputs/sub_v2_decoupled_g5_t2_w040_thr041.csv'
with open(path,'w',encoding='utf-8',newline='') as f:
    wr=csv.writer(f,lineterminator='\n'); wr.writerow(['ID','Predicted'])
    for rid in ids: wr.writerow([rid,rle_encode((prob[rid]>thr).astype(np.uint8))])
def dec(rle,h,w):
    out=np.zeros(h*w,np.uint8); s=str(rle).strip()
    if s:
        t=s.split()
        for i in range(0,len(t),2): st=int(t[i])-1; ln=int(t[i+1]); out[st:st+ln]=1
    return out.reshape((h,w),order='F')
df=pd.read_csv(path,dtype={'ID':str},keep_default_na=False); ref=pd.read_csv(ROOT/'outputs/sub_v2_folds0to1_fusion_calibrated.csv',dtype={'ID':str},keep_default_na=False); refm={r.ID:r.Predicted for r in ref.itertuples(index=False)}
empty=0;areas=[];dices=[]
for r in df.itertuples(index=False):
    h,w=hw[str(r.ID)]; m=dec(r.Predicted,h,w); mr=dec(refm[str(r.ID)],h,w); empty+=int(m.sum()==0); areas.append(float(m.mean()))
    inter=int((m&mr).sum()); dices.append(1.0 if (m.sum()+mr.sum())==0 else 2*inter/(m.sum()+mr.sum()))
raw=path.read_bytes(); res={'file':path.name,'MB':round(len(raw)/1e6,3),'lines':raw.count(b'\n')+(0 if raw.endswith(b'\n') else 1),'rows':len(df),'empty':int(empty),'mean_area':float(np.mean(areas)),'dice_vs_calibrated':float(np.mean(dices)),'id_order':df.ID.tolist()==ids}
print('csv',res,flush=True)
out={'stats':stats,'corr_global':corr,'gate':gate,'decoupled':res,'threshold':thr,'weights':{'trufor':0.4,'global':0.6}}
json.dump(out,open(ROOT/'outputs/phase5_v2/stage1_decoupled_report.json','w'),indent=2)
md=['# Stage 1 Decoupled Fusion','','## Gate',str(gate),'','## Stats','~~~json',json.dumps(stats,indent=2),'~~~','','## Corr','~~~json',json.dumps(corr,indent=2),'~~~','','## CSV','~~~json',json.dumps(res,indent=2),'~~~']
(ROOT/'outputs/phase5_v2/stage1_decoupled_report.md').write_text('\n'.join(md),encoding='utf-8')
