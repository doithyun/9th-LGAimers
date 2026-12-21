"""Pure pandas V14 features shared by training and offline inference.

The inference transform is row-independent: its only mutable inputs are one
test row and a state fitted on official train history.  No statistic is fitted
from the test frame, including category/player coverage or fallback priors.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore',category=pd.errors.PerformanceWarning)

PITCHER_RATE_COLS=[
    'asof_pitcher_success_rate','asof_pitcher_reverse_rate',
    'asof_pitcher_middle_rate','asof_pitcher_ball_rate','asof_pitcher_strike_rate',
]
PITCHMIX_RATE_COLS=[
    'asof_pitcher_fastball_rate','asof_pitcher_breaking_rate','asof_pitcher_offspeed_rate',
]
BATTER_RATE_COLS=['asof_batter_success_rate','asof_batter_middle_rate']
V14_TRUE_ANCHOR='v14_true_prior_anchor'
V14_BLEND_ANCHOR='v14_blended_anchor'
CAREER_ANCHOR='smooth_asof_pitcher_success_rate_500'
STATE_ANCHOR='v10_state_anchor'
GATE_COL='v10_pitcher_gate'

def safe_rate(frame,column,fallback):
    value=pd.to_numeric(frame[column],errors='coerce')
    value=value.fillna(fallback if isinstance(fallback,pd.Series) else float(fallback))
    return value.clip(.001,.999)

def previous_snapshot_lookup(frame,entity_col,snapshot_cols,prefix):
    ordered=frame.assign(_v14_order=np.arange(len(frame),dtype=np.int64)).sort_values(
        ['season','_v14_order'],kind='stable'
    )
    last=ordered.groupby([entity_col,'season'],sort=False,observed=True).tail(1)
    last=last[[entity_col,'season',*snapshot_cols]].copy()
    pieces=[]
    for destination in sorted(int(x) for x in frame.season.unique()):
        source=last[last.season<destination].sort_values('season')
        if source.empty: continue
        source=source.drop_duplicates(entity_col,keep='last').copy()
        source[f'{prefix}_source_season']=source.season.astype(np.int16)
        source['season']=destination
        source=source.rename(columns={c:f'{prefix}_{c}' for c in snapshot_cols})
        pieces.append(source)
    if pieces: return pd.concat(pieces,ignore_index=True)
    return pd.DataFrame(columns=[entity_col,'season',f'{prefix}_source_season',*[f'{prefix}_{c}' for c in snapshot_cols]])

def _defaults_table(lookup,rate_cols,prior_prefix,table_prefix):
    if lookup.empty:
        return pd.DataFrame(columns=['season',*[f'{table_prefix}_{c}' for c in rate_cols]])
    cols={f'{prior_prefix}_{c}':'median' for c in rate_cols}
    out=lookup.groupby('season',as_index=False).agg(cols)
    return out.rename(columns={f'{prior_prefix}_{c}':f'{table_prefix}_{c}' for c in rate_cols})

def _add_rate_block(frame,n_col,rate_cols,prefix,prior_prefix,default_prefix,strengths):
    current_n=pd.to_numeric(frame[n_col],errors='coerce').fillna(0).clip(lower=0)
    prior_n=pd.to_numeric(frame[f'{prior_prefix}_{n_col}'],errors='coerce')
    valid=prior_n.notna()&current_n.ge(prior_n)
    season_n=(current_n-prior_n).where(valid,current_n).clip(lower=0)
    frame[f'{prefix}_n']=season_n.astype(np.float32)
    frame[f'{prefix}_log_n']=np.log1p(season_n).astype(np.float32)
    frame[f'{prefix}_is_new']=(~valid).astype(np.int8)
    frame[f'{prefix}_career_share']=(season_n/(current_n+1)).clip(0,1).astype(np.float32)
    for k in strengths:
        frame[f'{prefix}_reliability_{k}']=(season_n/(season_n+k)).astype(np.float32)
    for rate_col in rate_cols:
        short=rate_col.removeprefix('asof_').removesuffix('_rate')
        current=safe_rate(frame,rate_col,.5).astype(float)
        prior=pd.to_numeric(frame[f'{prior_prefix}_{rate_col}'],errors='coerce').clip(0,1)
        fallback=pd.to_numeric(frame[f'{default_prefix}_{rate_col}'],errors='coerce').fillna(.5).clip(0,1)
        prior_effective=prior.where(valid,fallback).fillna(fallback).clip(0,1)
        season_sum=(current_n*current-prior_n*prior).where(valid,current_n*current)
        season_sum=season_sum.clip(lower=0).clip(upper=season_n)
        raw=(season_sum/season_n.replace(0,np.nan)).fillna(prior_effective)
        frame[f'{prefix}_{short}_prior']=prior_effective.astype(np.float32)
        frame[f'{prefix}_{short}_raw']=raw.astype(np.float32)
        frame[f'{prefix}_{short}_delta_prior']=(raw-prior_effective).astype(np.float32)
        frame[f'{prefix}_{short}_delta_career']=(raw-current).astype(np.float32)
        for k in strengths:
            posterior=(season_sum+k*prior_effective)/(season_n+k)
            frame[f'{prefix}_{short}_true_smooth_{k}']=posterior.astype(np.float32)
            frame[f'{prefix}_{short}_posterior_sd_{k}']=np.sqrt(
                posterior*(1-posterior)/(season_n+k+1)
            ).astype(np.float32)

def _snapshot_specs():
    pitcher=list(dict.fromkeys(['asof_pitcher_n',*PITCHER_RATE_COLS,'asof_pitcher_pitchmix_n',*PITCHMIX_RATE_COLS]))
    batter=['asof_batter_n',*BATTER_RATE_COLS]
    return pitcher,batter

def add_v14_current_season_features(frame):
    """Chronological train/OOF transform using only earlier-season snapshots."""
    out=frame.copy(); pitcher_cols,batter_cols=_snapshot_specs()
    pl=previous_snapshot_lookup(out,'pitcher_id',pitcher_cols,'v14_prior_pitcher')
    bl=previous_snapshot_lookup(out,'batter_id',batter_cols,'v14_prior_batter')
    pdflt=_defaults_table(pl,[*PITCHER_RATE_COLS,*PITCHMIX_RATE_COLS],'v14_prior_pitcher','v14_default_pitcher')
    bdflt=_defaults_table(bl,BATTER_RATE_COLS,'v14_prior_batter','v14_default_batter')
    out=out.merge(pl,on=['pitcher_id','season'],how='left',validate='many_to_one')
    out=out.merge(bl,on=['batter_id','season'],how='left',validate='many_to_one')
    out=out.merge(pdflt,on='season',how='left',validate='many_to_one')
    out=out.merge(bdflt,on='season',how='left',validate='many_to_one')
    out['v14_pitcher_previous_gap']=(out.season-out.v14_prior_pitcher_source_season).fillna(99).clip(0,99).astype(np.float32)
    out['v14_batter_previous_gap']=(out.season-out.v14_prior_batter_source_season).fillna(99).clip(0,99).astype(np.float32)
    _add_rate_block(out,'asof_pitcher_n',PITCHER_RATE_COLS,'v14_season_pitcher','v14_prior_pitcher','v14_default_pitcher',(10,30,80,200))
    _add_rate_block(out,'asof_pitcher_pitchmix_n',PITCHMIX_RATE_COLS,'v14_season_pitchmix','v14_prior_pitcher','v14_default_pitcher',(20,60,150))
    _add_rate_block(out,'asof_batter_n',BATTER_RATE_COLS,'v14_season_batter','v14_prior_batter','v14_default_batter',(20,60,150))
    return out.drop(columns=[c for c in out if c.startswith('v14_prior_') or c.startswith('v14_default_')])

def fit_v14_inference_state(train):
    """Fit immutable snapshots/defaults on official train only."""
    pitcher_cols,batter_cols=_snapshot_specs()
    ordered=train.assign(_v14_order=np.arange(len(train),dtype=np.int64)).sort_values(
        ['season','_v14_order'],kind='stable'
    )
    p=ordered.groupby('pitcher_id',sort=False,observed=True).tail(1)[['pitcher_id','season',*pitcher_cols]].copy()
    b=ordered.groupby('batter_id',sort=False,observed=True).tail(1)[['batter_id','season',*batter_cols]].copy()
    p=p.rename(columns={'season':'v14_prior_pitcher_source_season',**{c:f'v14_prior_pitcher_{c}' for c in pitcher_cols}})
    b=b.rename(columns={'season':'v14_prior_batter_source_season',**{c:f'v14_prior_batter_{c}' for c in batter_cols}})
    pdefaults={c:float(pd.to_numeric(p[f'v14_prior_pitcher_{c}'],errors='coerce').median()) for c in [*PITCHER_RATE_COLS,*PITCHMIX_RATE_COLS]}
    bdefaults={c:float(pd.to_numeric(b[f'v14_prior_batter_{c}'],errors='coerce').median()) for c in BATTER_RATE_COLS}
    return {'version':'v14_feature_state_1','pitcher_snapshot':p.reset_index(drop=True),'batter_snapshot':b.reset_index(drop=True),'pitcher_defaults':pdefaults,'batter_defaults':bdefaults}

def apply_v14_inference_features(frame,state):
    """Apply train-fitted state; invariant to test order and test subset."""
    if state.get('version')!='v14_feature_state_1': raise ValueError('invalid V14 feature state')
    out=frame.copy().merge(state['pitcher_snapshot'],on='pitcher_id',how='left',validate='many_to_one')
    out=out.merge(state['batter_snapshot'],on='batter_id',how='left',validate='many_to_one')
    for c,v in state['pitcher_defaults'].items(): out[f'v14_default_pitcher_{c}']=np.float32(v)
    for c,v in state['batter_defaults'].items(): out[f'v14_default_batter_{c}']=np.float32(v)
    out['v14_pitcher_previous_gap']=(out.season-out.v14_prior_pitcher_source_season).fillna(99).clip(0,99).astype(np.float32)
    out['v14_batter_previous_gap']=(out.season-out.v14_prior_batter_source_season).fillna(99).clip(0,99).astype(np.float32)
    _add_rate_block(out,'asof_pitcher_n',PITCHER_RATE_COLS,'v14_season_pitcher','v14_prior_pitcher','v14_default_pitcher',(10,30,80,200))
    _add_rate_block(out,'asof_pitcher_pitchmix_n',PITCHMIX_RATE_COLS,'v14_season_pitchmix','v14_prior_pitcher','v14_default_pitcher',(20,60,150))
    _add_rate_block(out,'asof_batter_n',BATTER_RATE_COLS,'v14_season_batter','v14_prior_batter','v14_default_batter',(20,60,150))
    return out.drop(columns=[c for c in out if c.startswith('v14_prior_') or c.startswith('v14_default_')])

def add_v14_anchors(fit,valid=None):
    frames=(fit,) if valid is None else (fit,valid)
    for frame in frames:
        true=safe_rate(frame,'v14_season_pitcher_pitcher_success_true_smooth_30',safe_rate(frame,STATE_ANCHOR,safe_rate(frame,CAREER_ANCHOR,.5)))
        state=safe_rate(frame,STATE_ANCHOR,true)
        n=pd.to_numeric(frame['v14_season_pitcher_n'],errors='coerce').fillna(0).clip(lower=0)
        local=(.35+.45*n/(n+80)).clip(.35,.80)
        frame[V14_TRUE_ANCHOR]=true.clip(.03,.97).astype(np.float32)
        frame[V14_BLEND_ANCHOR]=(local*true+(1-local)*state).clip(.03,.97).astype(np.float32)
        frame[GATE_COL]=np.maximum(pd.to_numeric(frame[GATE_COL],errors='coerce').fillna(0),np.sqrt(n/(n+80))).astype(np.float32)
