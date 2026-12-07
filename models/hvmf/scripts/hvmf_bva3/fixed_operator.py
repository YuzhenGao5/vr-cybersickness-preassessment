"""Mode-isolated operators: fixed complete row geometry before per-row selection."""
import numpy as np
import torch

def operator(m,net,gt,ce2,joint,scale,history,a,phase,g,pos,acc,lo,hi,lop,hip,w,mode):
    h,base=m.encode_gt(net,gt,scale,history[:,-20:],a,phase)
    v,gap,count=m.causal_interval(history,lo,hi,lop,hip)
    temporal=m.temporal.features(h,a,phase,v,g,lo,hi,lop,hip,w,count,signed_distance=gap)
    spatial=m.features(h,a,phase,v,g,pos,acc,lo,hi,lop,hip,w,count,signed_distance=gap)
    cr=ce2(temporal,base);jr=joint(spatial,base)
    choose=torch.as_tensor(mode==2,device=base.device)
    raw=torch.where(choose[:,None,None],jr,cr)
    padded=torch.nn.functional.pad(temporal,(0,4))
    x=torch.where(choose[:,None],spatial,padded)
    return dict(h=h,GT_raw=base,temporal=temporal,spatial=spatial,ce2_raw=cr,joint_raw=jr,raw=raw,features=x)
