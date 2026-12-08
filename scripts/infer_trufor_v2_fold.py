import os,sys,json,time,argparse
os.environ["CUDA_VISIBLE_DEVICES"]="0"
sys.path.insert(0,'D:/projects/AIGC_Detection_Project')
from pathlib import Path
import numpy as np,pandas as pd,cv2,torch
import dataset as D
from models.iml_pretrained import TruForIML
from metrics_and_loss import rle_decode,compute_image_metrics
ROOT=Path('D:/projects/AIGC_Detection_Project')
def tta(model,rgb,tile,views=4):
    ps=[]
    for v in ['none','hflip','rot180','vflip'][:views]:
        img=rgb
        if v=='hflip': img=rgb[:,::-1]
        elif v=='vflip': img=rgb[::-1,:]
        elif v=='rot180': img=rgb[::-1,::-1]
        p=model.predict_native(np.ascontiguousarray(img),tile_size=tile,overlap=0.33,batch_size=2)
        if v=='hflip': p=p[:,::-1]
        elif v=='vflip': p=p[::-1,:]
        elif v=='rot180': p=p[::-1,::-1]
        ps.append(p)
    return np.mean(ps,axis=0)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--fold',type=int,required=True); args=ap.parse_args()
    out=ROOT/f'outputs/phase5_v2/trufor_v2_1to1/fold{args.fold}'; tc=ROOT/f'outputs/test_prob_cache/v2_trufor1to1_f{args.fold}'
    out.mkdir(parents=True,exist_ok=True); tc.mkdir(parents=True,exist_ok=True)
    split=pd.read_csv(ROOT/'splits/folds_phash5.csv',dtype={'ID':str}); split['ID']=split['ID'].str.zfill(6)
    ids=split.loc[split.fold==args.fold,'ID'].tolist(); meta=D.meta_lookup(D.load_train_meta()); paths=D.dataset_paths()
    test=pd.read_csv(ROOT/'AIGC Detection Dataset 2026/test.csv',dtype={'ID':str}); test['ID']=test['ID'].str.zfill(6)
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False); model=TruForIML(device='cuda'); model.load_state_dict(ck['model']); model.eval()
    oof=out/'oof'; oof.mkdir(parents=True,exist_ok=True)
    for n,rid in enumerate(ids,1):
        h,w,ann=meta[rid]; bgr=cv2.imread(str(paths['train_images']/f'{rid}.webp')); rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        np.save(oof/f'{rid}.npy',tta(model,rgb,640,4).astype(np.float16))
        if n%10==0: print('oof',n,flush=True)
    for n,r in enumerate(test.itertuples(index=False),1):
        rid=str(r.ID); bgr=cv2.imread(str(paths['test_images']/f'{rid}.webp')); rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        np.save(tc/f'{rid}.npy',tta(model,rgb,640,4).astype(np.float16))
        if n%10==0: print('test',n,flush=True)
    F=[];B=[];fg=[]
    for rid in ids:
        h,w,ann=meta[rid]; g=rle_decode(ann,(h,w)).astype(bool); p=np.load(oof/f'{rid}.npy').astype(np.float32)
        bins=np.clip((p*100).astype(np.int32),0,100); F.append(np.bincount(bins[g],minlength=101)[:101]); B.append(np.bincount(bins[~g],minlength=101)[:101]); fg.append(g.sum())
    F=np.array(F);B=np.array(B);fg=np.array(fg);best=(-1,.5)
    for t in np.arange(.1,.901,.05):
        idx=int(round(t*100)); inter=F[:,idx:].sum(1); pred=inter+B[:,idx:].sum(1); union=pred+fg-inter
        iou=np.where(union>0,inter/np.maximum(union,1),1); rec=inter/np.maximum(fg,1); sc=float((.7*iou+.3*rec).mean())
        if sc>best[0]: best=(sc,float(t))
    json.dump({'best_score':best[0],'best_threshold':best[1],'n':len(ids)},open(out/'oof_metrics.json','w'),indent=2)
    print('best',best,flush=True)
if __name__=='__main__': main()
