"""Equations 33-36: balanced classification + local SSIM + saliency MSE."""
import torch
from torch.nn import functional as F


def mean_local(x,valid,size):
    numerator=F.avg_pool2d(x*valid,size,1,size//2)
    denominator=F.avg_pool2d(valid,size,1,size//2)
    return numerator/denominator.clamp_min(1e-8)


def cascade_loss(output,target,ssim_window=11,ignore_index=255,weights=(1.,1.,1.)):
    if ssim_window<1 or ssim_window%2!=1 or len(weights)!=3 or min(weights)<0 or sum(weights)==0:
        raise ValueError('Invalid cascade loss configuration')
    logits=output['logits'].float()
    if target.ndim==3:target=target[:,None]
    valid=(target!=ignore_index).float()
    if not valid.any():return logits.sum()*0,{'classification':0.,'ssim':0.,'mse':0.}
    y=target.masked_fill(target==ignore_index,0).float()
    if ((y!=0)&(y!=1)).any():raise ValueError('Expected binary labels or ignore index')
    positive=valid*y;negative=valid*(1-y)
    axes=(1,2,3)
    pos=(-(F.logsigmoid(logits))*positive).sum(axes)/positive.sum(axes).clamp_min(1)
    neg=(-(F.logsigmoid(-logits))*negative).sum(axes)/negative.sum(axes).clamp_min(1)
    active=valid.sum(axes)>0
    classification=(pos+neg)[active].mean()
    p=logits.sigmoid()
    mx,my=mean_local(p,valid,ssim_window),mean_local(y,valid,ssim_window)
    vx=(mean_local(p.square(),valid,ssim_window)-mx.square()).clamp_min(0)
    vy=(mean_local(y.square(),valid,ssim_window)-my.square()).clamp_min(0)
    cov=mean_local(p*y,valid,ssim_window)-mx*my
    c1,c2=.01**2,.03**2
    similarity=((2*mx*my+c1)*(2*cov+c2))/((mx.square()+my.square()+c1)*(vx+vy+c2)).clamp_min(1e-8)
    ssim=((1-similarity)*valid).sum()/valid.sum()
    mse=((p-y).square()*valid).sum()/valid.sum()
    loss=weights[0]*classification+weights[1]*ssim+weights[2]*mse
    return loss,{k:float(v.detach()) for k,v in zip(('classification','ssim','mse'),(classification,ssim,mse))}
