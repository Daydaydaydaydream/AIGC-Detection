import os,sys,json,time,argparse
os.environ["CUDA_VISIBLE_DEVICES"]="0"
sys.path.insert(0,'D:/projects/AIGC_Detection_Project')
from pathlib import Path
import numpy as np,pandas as pd,cv2,torch
import dataset as D,train
from train_global1024_v2 import Global7,fit_image,MEAN,STD,FC
from metrics_and_loss import rle_decode,compute_image_metrics
ROOT=Path('D:/projects/AIGC_Detection_Project')
OUT=TC=None
SIZE=1024
def prep(rgb,fore):
    rgb,box=fit_image(rgb,SIZE,cv2.INTER_AREA)
    f=cv2.imread(str(fore),cv2.IMREAD_UNCHANGED)
    if f.shape[:2]!=(SIZE,SIZE): f=cv2.resize(f,(SIZE,SIZE),interpolation=cv2.INTER_AREA)
    x=np.concatenate([((rgb.astype(np.float32)/255.0-MEAN)/STD).transpose(2,0,1), (f.astype(np.float32)/127.5-1).transpose(2,0,1)],0)
    return torch.from_numpy(x)[None].float(),box
@torch.no_grad()
def predict(rgb,fore,model):
    x,box=prep(rgb,fore); x=x.cuda(); acc=0; n=0
    with torch.amp.autocast('cuda',dtype=torch.bfloat16):
        for k in range(4):
            for flip in (False, True):
                xv=torch.rot90(x,k,dims=(2,3))
                if flip: xv=torch.flip(xv,[3])
                p=torch.sigmoid(model(xv).float())
                if flip: p=torch.flip(p,[3])
                p=torch.rot90(p,-k,dims=(2,3))
                acc=acc+p; n+=1
    p=(acc/n)[0,0].cpu().numpy(); top,left,nh,nw=box
    p=p[top:top+nh,left:left+nw]
    import cv2 as cv
    return cv.resize(p,(rgb.shape[1],rgb.shape[0]),interpolation=cv.INTER_LINEAR)
def run(ids,img_dir,out_dir,meta,fore_dir):
    model=Global7().cuda().eval(); ck=torch.load(OUT/'best.pt',map_location='cpu',weights_only=False); model.load_state_dict(ck['model'])
    t0=time.time()
    for n,rid in enumerate(ids,1):
        bgr=cv2.imread(str(Path(img_dir)/f'{rid}.webp')); rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        p=predict(rgb,fore_dir/f'{rid}.png',model).astype(np.float16)
        np.save(Path(out_dir)/f'{rid}.npy',p)
        if n%10==0: print(f'{n}/{len(ids)} {time.time()-t0:.0f}s',flush=True)
def main():
    global OUT,TC
    ap=argparse.ArgumentParser(); ap.add_argument('--fold',type=int,required=True); args=ap.parse_args()
    OUT=ROOT/f'outputs/phase5_v2/global1024_seg/fold{args.fold}'; TC=ROOT/f'outputs/test_prob_cache/v2_global1024_seg_f{args.fold}'
    OUT.mkdir(parents=True,exist_ok=True); TC.mkdir(parents=True,exist_ok=True)
    split=pd.read_csv(ROOT/'splits/folds_phash5.csv',dtype={'ID':str}); split['ID']=split['ID'].str.zfill(6)
    meta=D.meta_lookup(D.load_train_meta()); paths=D.dataset_paths()
    ids_oof=split.loc[split.fold==args.fold,'ID'].tolist(); test=pd.read_csv(ROOT/'AIGC Detection Dataset 2026/test.csv',dtype={'ID':str}); test['ID']=test['ID'].str.zfill(6)
    oofdir=OUT/'oof'; oofdir.mkdir(exist_ok=True); print('OOF',len(ids_oof),flush=True); run(ids_oof,paths['train_images'],oofdir,meta,FC)
    print('TEST',len(test),flush=True); run(test.ID.tolist(),paths['test_images'],TC,None,FC)
    F=[];B=[];fg=[]
    for rid in ids_oof:
        h,w,ann=meta[rid]; g=rle_decode(ann,(h,w)).astype(bool); p=np.load(oofdir/f'{rid}.npy').astype(np.float32)
        bins=np.clip((p*100).astype(np.int32),0,100); F.append(np.bincount(bins[g],minlength=101)[:101]); B.append(np.bincount(bins[~g],minlength=101)[:101]); fg.append(g.sum())
    F=np.array(F);B=np.array(B);fg=np.array(fg); best=(-1,.5)
    for t in np.arange(.1,.901,.05):
        idx=int(round(t*100)); inter=F[:,idx:].sum(1); pred=inter+B[:,idx:].sum(1); union=pred+fg-inter
        iou=np.where(union>0,inter/np.maximum(union,1),1); rec=inter/np.maximum(fg,1); sc=float((.7*iou+.3*rec).mean())
        if sc>best[0]: best=(sc,float(t))
    json.dump({'best_score':best[0],'best_threshold':best[1],'n':len(ids_oof)},open(OUT/'oof_metrics.json','w'),indent=2)
    print('best',best,flush=True)
if __name__=='__main__': main()
