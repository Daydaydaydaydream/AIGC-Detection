"""Global 1024 RGB+4ch chroma SegFormer-B4 training (Fold k)."""
from __future__ import annotations
import os,sys,argparse,json,time,random
from pathlib import Path
import cv2,numpy as np,pandas as pd,torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT))
import dataset as D, train
from losses.metric_aligned import MetricAlignedSegLoss
from metrics_and_loss import rle_decode,compute_image_metrics
OUTBASE=ROOT/'outputs/phase5_v2/global1024_seg'; FC=ROOT/'outputs/forensic_cache/global1024_chroma_png'
MEAN=np.array([0.485,0.456,0.406],np.float32); STD=np.array([0.229,0.224,0.225],np.float32)


def fit_image(img,size,interp=cv2.INTER_AREA):
    h,w=img.shape[:2]; s=size/max(h,w); nw,nh=max(1,int(round(w*s))),max(1,int(round(h*s)))
    y=cv2.resize(img,(nw,nh),interpolation=interp)
    top=(size-nh)//2; left=(size-nw)//2
    y=cv2.copyMakeBorder(y,top,size-nh-top,left,size-nw-left,cv2.BORDER_REFLECT_101)
    return y,(top,left,nh,nw)


class DS(Dataset):
    def __init__(self,ids,meta,paths,train_mode,size=1024,seed=42):
        self.ids=list(ids); self.meta=meta; self.paths=paths; self.train=train_mode; self.size=size; self.seed=seed
    def __len__(self): return len(self.ids)
    def __getitem__(self,i):
        rid=self.ids[i]; h,w,ann=self.meta[rid]
        bgr=cv2.imread(str(self.paths['train_images']/f'{rid}.webp')); rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        gt=rle_decode(ann,(h,w)).astype(np.uint8)
        rgb,box=fit_image(rgb,self.size,cv2.INTER_AREA); gt,_=fit_image(gt,self.size,cv2.INTER_NEAREST)
        f=cv2.imread(str(FC/f'{rid}.png'),cv2.IMREAD_UNCHANGED)
        if f.shape[:2]!=(self.size,self.size): f=cv2.resize(f,(self.size,self.size),interpolation=cv2.INTER_AREA)
        if self.train:
            rng=random.Random(self.seed+i*1009)
            if rng.random()<.5: rgb=rgb[:,::-1];gt=gt[:,::-1];f=f[:,::-1]
            if rng.random()<.5: rgb=rgb[::-1];gt=gt[::-1];f=f[::-1]
            k=rng.randrange(4)
            if k: rgb=np.rot90(rgb,k);gt=np.rot90(gt,k);f=np.rot90(f,k)
        rgb=np.ascontiguousarray(rgb).astype(np.float32)/255.0
        rgb=(rgb-MEAN)/STD
        fore=np.ascontiguousarray(f).astype(np.float32)/127.5-1.0
        x=np.concatenate([rgb.transpose(2,0,1),fore.transpose(2,0,1)],axis=0)
        return {'image':torch.from_numpy(x).float(),'mask':torch.from_numpy((gt>0).astype(np.float32))[None],'id':rid}


class Global7(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.base=train.SegformerB4(pretrained=True)
        conv=self.base.net.segformer.stages[0].patch_embeddings.proj
        new=torch.nn.Conv2d(7,conv.out_channels,conv.kernel_size,conv.stride,conv.padding,conv.dilation,conv.groups,conv.bias is not None)
        with torch.no_grad():
            new.weight[:, :3]=conv.weight; new.weight[:,3:]=0
            if conv.bias is not None: new.bias.copy_(conv.bias)
        self.base.net.segformer.stages[0].patch_embeddings.proj=new
        self.base.net.gradient_checkpointing_enable()
    def forward(self,x):
        out=self.base.net(pixel_values=x); lg=out.logits if hasattr(out,'logits') else out[0]
        return F.interpolate(lg,size=x.shape[-2:],mode='bilinear',align_corners=False)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--fold',type=int,default=0); ap.add_argument('--size',type=int,default=1024)
    ap.add_argument('--batch',type=int,default=2); ap.add_argument('--accum',type=int,default=8); ap.add_argument('--epochs',type=int,default=15)
    args=ap.parse_args(); device='cuda'; torch.manual_seed(42); np.random.seed(42)
    split=pd.read_csv(ROOT/'splits/folds_phash5.csv',dtype={'ID':str}); split['ID']=split['ID'].str.zfill(6)
    ids_tr=split.loc[split.fold!=args.fold,'ID'].tolist(); ids_va=split.loc[split.fold==args.fold,'ID'].tolist()
    meta=D.meta_lookup(D.load_train_meta()); paths=D.dataset_paths()
    ds=DS(ids_tr,meta,paths,True,args.size); loader=DataLoader(ds,batch_size=args.batch,shuffle=True,num_workers=4,pin_memory=True,drop_last=True)
    out=OUTBASE/f'fold{args.fold}'; out.mkdir(parents=True,exist_ok=True)
    model=Global7().to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-2)
    crit=MetricAlignedSegLoss(reduction='sample',bce_weight=.4,tversky_weight=.6,tversky_alpha=.45,tversky_beta=.55,lovasz_weight=.25,lovasz_start_epoch=5)
    for ep in range(args.epochs):
        crit.set_epoch(ep); model.train(); opt.zero_grad(set_to_none=True); run=0
        for i,b in enumerate(loader):
            x=b['image'].to(device); y=b['mask'].to(device)
            with torch.amp.autocast('cuda',dtype=torch.bfloat16):
                logits=model(x); loss=crit(logits,y)
            (loss/args.accum).backward()
            if (i+1)%args.accum==0:
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); opt.zero_grad(set_to_none=True)
            run+=float(loss.detach())
            if i%50==0: print(f'[g1024 fold{args.fold}] ep{ep+1} step{i} loss{run/(i+1):.4f}',flush=True)
        torch.save({'model':model.state_dict(),'epoch':ep,'size':args.size},out/'last.pt')
        print(f'[g1024] ep{ep+1} done',flush=True)
    torch.save({'model':model.state_dict(),'size':args.size},out/'best.pt')
    print('done',out,flush=True)


if __name__=='__main__': main()
