"""V15: anchored multi-task model using labels recovered from official as-of deltas.

Auxiliary labels are reconstructed only for official train rows and only from
the next row of the same pitcher in the same season. They are never features,
never computed for test rows, and never cross a forward-validation boundary.
"""
from __future__ import annotations
import argparse,gc,json,math,time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset

from train_initial import ID_COL,SEED,TARGET_COL,brier_metrics,print_metrics,resolve_data_dir,seed_everything
from train_forward_v2 import recency_weights
from train_rank_v3 import add_temporal_target_encodings
from train_rank_v10 import V10_CAT_COLS,add_multi_horizon_encodings,add_v10_anchors,add_v10_row_features,build_inputs as build_v10_inputs
import v14_features as v14f

VERSION='v15_asof_multitask_1'
FOLDS=(2022,2023,2024)
AUX_RATE_COLS=[
    'asof_pitcher_reverse_rate','asof_pitcher_middle_rate',
    'asof_pitcher_ball_rate','asof_pitcher_strike_rate',
]
AUX_NAMES=['reverse','middle','ball','strike']

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,default=None)
    p.add_argument('--output-dir',type=Path,default=Path('baseball_artifacts_v15'))
    p.add_argument('--folds',type=str,default='2022,2023,2024')
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=8192)
    p.add_argument('--learning-rate',type=float,default=6e-4)
    p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--patience',type=int,default=2)
    p.add_argument('--brier-loss-weight',type=float,default=.45)
    p.add_argument('--aux-loss-weight',type=float,default=.15)
    p.add_argument('--recency-decay',type=float,default=.5)
    p.add_argument('--min-season-weight',type=float,default=.1)
    p.add_argument('--seed',type=int,default=1515)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--previous-v12',type=Path,default=None)
    p.add_argument('--previous-v14',type=Path,default=None)
    return p.parse_args()

def derive_auxiliary_labels(raw):
    """Return labels/masks keyed by row_id; no label column enters model inputs."""
    group=raw.groupby('pitcher_id',sort=False,observed=True)
    next_n=group['asof_pitcher_n'].shift(-1)
    next_season=group['season'].shift(-1)
    step=(next_season.eq(raw.season)&(next_n-raw.asof_pitcher_n).between(.99,1.01))
    out=pd.DataFrame({ID_COL:raw[ID_COL].astype(str)})
    for name,column in zip(AUX_NAMES,AUX_RATE_COLS):
        next_rate=group[column].shift(-1)
        delta=next_n*next_rate-raw.asof_pitcher_n*raw[column]
        valid=step&delta.notna()&raw[column].notna()&next_rate.notna()
        out[f'aux_{name}']=(delta>.5).astype(np.float32)
        out[f'aux_{name}_mask']=valid.astype(np.float32)
    # Strong invariant: the exact same construction for success must recover y.
    next_success=group['asof_pitcher_success_rate'].shift(-1)
    delta_success=next_n*next_success-raw.asof_pitcher_n*raw.asof_pitcher_success_rate
    valid_success=step&delta_success.notna()&raw.asof_pitcher_success_rate.notna()&next_success.notna()
    recovered=(delta_success[valid_success]>.5).astype(np.int8).to_numpy()
    actual=raw.loc[valid_success,TARGET_COL].astype(np.int8).to_numpy()
    agreement=float(np.mean(recovered==actual))
    if agreement<.99999: raise RuntimeError(f'auxiliary reconstruction invariant failed: {agreement}')
    coverage=float(valid_success.mean())
    positives={name:float(out.loc[out[f'aux_{name}_mask'].eq(1),f'aux_{name}'].mean()) for name in AUX_NAMES}
    print(f'aux reconstruction coverage={coverage:.6f} success_agreement={agreement:.6f} positive_rates={positives}')
    return out.set_index(ID_COL),{'coverage':coverage,'success_agreement':agreement,'positive_rates':positives}

class MultiTaskDataset(Dataset):
    def __init__(self,cats,nums,anchor,gate,aux_anchor,target=None,aux=None,aux_mask=None,weight=None):
        self.cats=torch.from_numpy(cats.astype(np.int64,copy=False)); self.nums=torch.from_numpy(nums.astype(np.float32,copy=False))
        self.anchor=torch.from_numpy(anchor.astype(np.float32,copy=False)); self.gate=torch.from_numpy(gate.astype(np.float32,copy=False))
        self.aux_anchor=torch.from_numpy(aux_anchor.astype(np.float32,copy=False)); self.target=None if target is None else torch.from_numpy(target.astype(np.float32))
        self.aux=None if aux is None else torch.from_numpy(aux.astype(np.float32)); self.aux_mask=None if aux_mask is None else torch.from_numpy(aux_mask.astype(np.float32))
        self.weight=None if weight is None else torch.from_numpy(weight.astype(np.float32))
    def __len__(self): return len(self.cats)
    def __getitem__(self,i):
        base=(self.cats[i],self.nums[i],self.anchor[i],self.gate[i],self.aux_anchor[i])
        return base if self.target is None else (*base,self.target[i],self.aux[i],self.aux_mask[i],self.weight[i])

class MultiTaskAnchoredModel(nn.Module):
    def __init__(self,cat_cols,cardinalities,n_numeric,embedding_dim=12):
        super().__init__(); self.cat_cols=cat_cols
        self.embeddings=nn.ModuleList([nn.Embedding(c,embedding_dim,padding_idx=0) for c in cardinalities])
        self.linear_embeddings=nn.ModuleList([nn.Embedding(c,1,padding_idx=0) for c in cardinalities])
        self.global_indices=[i for i,c in enumerate(cat_cols) if c not in {'pitcher_id','batter_id'}]
        gw=len(self.global_indices)*embedding_dim+n_numeric; fw=len(cat_cols)*embedding_dim+n_numeric
        self.global_trunk=nn.Sequential(nn.Linear(gw,192),nn.BatchNorm1d(192),nn.SiLU(),nn.Dropout(.16),nn.Linear(192,64),nn.SiLU())
        self.id_trunk=nn.Sequential(nn.Linear(fw,192),nn.BatchNorm1d(192),nn.SiLU(),nn.Dropout(.22),nn.Linear(192,64),nn.SiLU())
        self.global_main=nn.Linear(64,1); self.id_main=nn.Linear(64,1); self.aux_head=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Dropout(.12),nn.Linear(64,len(AUX_NAMES)))
        self.global_scale=nn.Parameter(torch.tensor(.10)); self.id_scale=nn.Parameter(torch.tensor(.10)); self.fm_scale=nn.Parameter(torch.tensor(.02)); self.linear_scale=nn.Parameter(torch.tensor(.02)); self.aux_scale=nn.Parameter(torch.tensor(.10))
        for head in (self.global_main,self.id_main,self.aux_head[-1]): nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
    def forward(self,cats,nums,anchor,gate,aux_anchor):
        fields=[layer(cats[:,i]) for i,layer in enumerate(self.embeddings)]; stacked=torch.stack(fields,dim=1)
        gh=self.global_trunk(torch.cat([*[fields[i] for i in self.global_indices],nums],dim=1)); ih=self.id_trunk(torch.cat([stacked.flatten(1),nums],dim=1))
        summed=stacked.sum(1); fm=(.5*(summed.square()-stacked.square().sum(1))).sum(1)/math.sqrt(stacked.shape[2])
        linear=torch.stack([layer(cats[:,i]).squeeze(1) for i,layer in enumerate(self.linear_embeddings)],1).sum(1)
        main=anchor+self.global_scale*self.global_main(gh).squeeze(1)+gate*(self.id_scale*self.id_main(ih).squeeze(1)+self.fm_scale*fm+self.linear_scale*linear)
        aux=aux_anchor+self.aux_scale*self.aux_head(torch.cat([gh,ih],dim=1))
        return main,aux

def aux_anchor_logits(frame):
    matrix=np.column_stack([pd.to_numeric(frame[c],errors='coerce').fillna(.5).clip(.01,.99) for c in AUX_RATE_COLS]).astype(np.float32)
    return np.log(matrix/(1-matrix)).astype(np.float32)

@torch.no_grad()
def predict(model,loader,device):
    model.eval(); out=[]
    for cats,nums,anchor,gate,aux_anchor in loader:
        logits,_=model(cats.to(device),nums.to(device),anchor.to(device),gate.to(device),aux_anchor.to(device)); out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out)

def train_fold(fit,valid,aux_table,sample_weight,seed,label,args,out):
    seed_everything(seed)
    print(f'{label}: build encoded tensors (this can take 20-40 seconds)',flush=True)
    state,fit_inputs,valid_inputs=build_v10_inputs(fit,valid,v14f.V14_TRUE_ANCHOR)
    print(
        f'{label}: tensors ready numeric={len(state["numeric_cols"])} '
        f'train_rows={len(fit):,}',flush=True
    )
    ids=fit[ID_COL].astype(str); selected=aux_table.loc[ids]
    aux=np.column_stack([selected[f'aux_{n}'] for n in AUX_NAMES]).astype(np.float32)
    masks=np.column_stack([selected[f'aux_{n}_mask'] for n in AUX_NAMES]).astype(np.float32)
    print(f'{label}: align reconstructed auxiliary labels',flush=True)
    train_ds=MultiTaskDataset(*fit_inputs,aux_anchor_logits(fit),fit[TARGET_COL].to_numpy(np.float32),aux,masks,sample_weight)
    valid_ds=MultiTaskDataset(*valid_inputs,aux_anchor_logits(valid))
    loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=0,pin_memory=torch.cuda.is_available())
    valid_loader=DataLoader(valid_ds,batch_size=args.batch_size*2,shuffle=False,num_workers=0,pin_memory=torch.cuda.is_available())
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=MultiTaskAnchoredModel(V10_CAT_COLS,state['cardinalities'],len(state['numeric_cols'])).to(device)
    print(f'{label}: start GPU training on {device}',flush=True)
    checkpoint=out/f'v15_{label}.pt'
    if args.resume and checkpoint.exists(): model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)); print(label,'resumed epoch weights')
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=args.weight_decay); scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda'); bce=nn.BCEWithLogitsLoss(reduction='none')
    yv=valid[TARGET_COL].to_numpy(np.float32); best=float('inf');stale=0;best_epoch=0
    for epoch in range(1,args.epochs+1):
        model.train(); started=time.time(); loss_sum=0.; weight_sum=0.; every=max(1,len(loader)//4)
        for bi,batch in enumerate(loader,1):
            cats,nums,anchor,gate,aa,target,at,am,w=[x.to(device,non_blocking=True) for x in batch];optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda',enabled=device.type=='cuda'):
                main,aux_logits=model(cats,nums,anchor,gate,aa);prob=torch.sigmoid(main)
                main_loss=(1-args.brier_loss_weight)*bce(main,target)+args.brier_loss_weight*4*(prob-target).square()+2e-5*(main-anchor).square()
                aux_raw=bce(aux_logits,at);aux_loss=(aux_raw*am).sum(1)/am.sum(1).clamp_min(1)
                losses=main_loss+args.aux_loss_weight*aux_loss;loss=(losses*w).sum()/w.sum()
            scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(optimizer);scaler.update();loss_sum+=float((losses.detach()*w).sum());weight_sum+=float(w.sum())
            if bi%every==0 or bi==len(loader): print(f'{label} epoch={epoch:02d} progress={bi}/{len(loader)}',flush=True)
        pred=predict(model,valid_loader,device);m=brier_metrics(yv,pred);print(f'{label} epoch={epoch:02d} loss={loss_sum/weight_sum:.6f} val_brier={m["brier"]:.7f} seconds={time.time()-started:.1f}')
        if m['brier']<best-1e-7: best=m['brier'];best_epoch=epoch;stale=0;torch.save(model.state_dict(),checkpoint)
        else:
            stale+=1
            if stale>=args.patience: print(label,'early stopping');break
    model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True));pred=predict(model,valid_loader,device)
    state.update({'version':VERSION,'best_epoch':best_epoch,'aux_rate_cols':AUX_RATE_COLS,'seed':seed});joblib.dump(state,out/f'v15_{label}_preprocessor.joblib',compress=3)
    return pred

def main():
    args=parse_args();seed_everything(SEED);folds=tuple(int(x) for x in args.folds.split(',') if x.strip());bad=set(folds)-set(FOLDS)
    if bad: raise ValueError(f'bad folds {bad}')
    data_dir=resolve_data_dir(args.data_dir);out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True);print(f'data_dir={data_dir}\noutput_dir={out}\nV15 folds={folds} aux_weight={args.aux_loss_weight}')
    paths={s:out/f'v15_fold_{s}_predictions.csv' for s in FOLDS};need=[s for s in folds if not(args.resume and paths[s].exists())];outputs=[];metadata={}
    data=aux_table=None
    if need:
        raw=pd.read_csv(data_dir/'train.csv',encoding='utf-8-sig',low_memory=False);aux_table,aux_meta=derive_auxiliary_labels(raw);metadata['auxiliary']=aux_meta
        data=add_v10_row_features(v14f.add_v14_current_season_features(raw));del raw;gc.collect()
    for s in folds:
        if args.resume and paths[s].exists():
            z=pd.read_csv(paths[s]);
            if not z.model_version.eq(VERSION).all():raise RuntimeError('incompatible V15 fold')
            outputs.append(z);print('reuse',paths[s]);continue
        fit0=data[data.season<s].reset_index(drop=True);valid0=data[data.season==s].reset_index(drop=True);fit,valid,_=add_temporal_target_encodings(fit0,valid0,s);del fit0,valid0
        fit,valid,_=add_multi_horizon_encodings(fit,valid,s);add_v10_anchors(fit,valid);v14f.add_v14_anchors(fit,valid)
        weights=recency_weights(fit.season.to_numpy(),s-1,args.recency_decay,args.min_season_weight);y=valid[TARGET_COL].to_numpy(np.float32);label=f'multitask_{s}'
        pred=train_fold(fit,valid,aux_table,weights,args.seed+FOLDS.index(s),label,args,out);print_metrics(label,brier_metrics(y,pred))
        fold=pd.DataFrame({ID_COL:valid[ID_COL],'season':s,'model_version':VERSION,'target':y,'game_month':valid.game_month,'v14_season_n':valid.v14_season_pitcher_n,'v14_is_new':valid.v14_season_pitcher_is_new,'v15_multitask':pred})
        fold.to_csv(paths[s],index=False);outputs.append(fold);del fit,valid;gc.collect()
    by={int(x.season.iloc[0]):x for x in outputs}
    for s,p in paths.items():
        if s not in by and p.exists():by[s]=pd.read_csv(p)
    report={'version':VERSION,'metadata':metadata,'fold_metrics':{}}
    for s,z in by.items():report['fold_metrics'][str(s)]=brier_metrics(z.target,z.v15_multitask)
    if 2024 in by:
        z=by[2024].copy();y=z.target.to_numpy();
        if args.previous_v12 and args.previous_v12.exists():
            base=pd.read_csv(args.previous_v12,usecols=[ID_COL,'v12_selected_calibrated']);z=z.merge(base,on=ID_COL,validate='one_to_one');p0=z.v12_selected_calibrated.to_numpy();p1=z.v15_multitask.to_numpy();blends={}
            for w in [.1,.2,.3,.4,.5]:blends[str(w)]=brier_metrics(y,(1-w)*p0+w*p1);print_metrics(f'V12/V15 {w}',blends[str(w)])
            report['v12_blends']=blends
    if set(by)==set(FOLDS):pd.concat([by[s] for s in FOLDS],ignore_index=True).to_csv(out/'v15_oof_predictions.csv',index=False)
    with open(out/'metrics_v15.json','w',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print('Saved V15 artifacts to',out)

if __name__=='__main__':main()
