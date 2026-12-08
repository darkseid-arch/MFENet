"""MFENet: six-level GFP -> MFE -> SFG -> BOM -> saliency logit."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .blocks import Conv,Residual,SpatialPerception,MixedFeatureEnhancement,SemanticFeatureGuidance,resize
from .boundary import BoundaryOptimization


@dataclass
class ModelConfig:
    in_channels:int=3
    widths:tuple=(32,64,128,256,256,256)
    feature_channels:int=64
    ram_steps:int=3
    boundary_stacks:int=2
    freeze_bn:bool=False
    use_mfe:bool=True
    use_sfg:bool=True
    use_bom:bool=True


class GlobalFeaturePerception(nn.Module):
    def __init__(self,c):
        super().__init__()
        w=c.widths
        self.encoders=nn.ModuleList([
            nn.Sequential(Conv(c.in_channels,w[0]),Conv(w[0],w[0])),
            nn.Sequential(Conv(w[0],w[1],1),Conv(w[1],w[1],1)),
            nn.Sequential(Conv(w[1],w[2]),Conv(w[2],w[2])),
            nn.Sequential(Conv(w[2],w[3],5),Conv(w[3],w[3],5)),
            nn.Sequential(Residual(w[3],w[4]),Residual(w[4],w[4])),
            nn.Sequential(Residual(w[4],w[5]),Residual(w[5],w[5]))])
        self.spm=nn.ModuleList([SpatialPerception(width) for width in w])
        self.links=nn.ModuleList([nn.Conv2d(w[i+1],w[i],1) for i in range(5)])
        self.decoders=nn.ModuleList([nn.Sequential(nn.ConvTranspose2d(2*width,width,3,padding=1),
                                     Conv(width,width,k)) for width,k in zip(w,(3,1,3,5,3,3))])
        self.project=nn.ModuleList([Conv(width,c.feature_channels,1) for width in w])

    def forward(self,x):
        enc=[]
        for i,encoder in enumerate(self.encoders):
            if i<5:x=F.max_pool2d(x,2)
            x=encoder(x);enc.append(x)
        dec=[None]*6
        for i in range(5,-1,-1):
            other=enc[i] if i==5 else self.links[i](resize(dec[i+1],enc[i]))
            dec[i]=self.decoders[i](torch.cat((self.spm[i](enc[i]),other),1))
        return [block(x) for block,x in zip(self.project,dec)]


class MFENet(nn.Module):
    def __init__(self,config=None):
        super().__init__()
        self.config=config if isinstance(config,ModelConfig) else ModelConfig(**(config or {}))
        c=self.config
        if c.in_channels not in (1,3) or len(c.widths)!=6 or min(c.widths)<8 or c.feature_channels<8 or min(c.ram_steps,c.boundary_stacks)<1:
            raise ValueError('Require 1/3 input bands, six widths>=8, feature width>=8 and positive recurrence/stacks')
        self.gfp=GlobalFeaturePerception(c)
        self.mfe=MixedFeatureEnhancement(c.feature_channels)
        self.sfg=SemanticFeatureGuidance(c.feature_channels,c.ram_steps)
        self.bom=BoundaryOptimization(c.feature_channels,c.boundary_stacks)
        self.head=nn.Conv2d(c.feature_channels,1,1)
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module,(nn.Conv2d,nn.ConvTranspose2d)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:nn.init.zeros_(module.bias)
        elif isinstance(module,nn.BatchNorm2d):
            nn.init.ones_(module.weight);nn.init.zeros_(module.bias)

    def train(self,mode=True):
        super().train(mode)
        if self.config.freeze_bn:
            for module in self.modules():
                if isinstance(module,nn.BatchNorm2d):module.eval()
        return self

    def forward(self,image):
        if image.ndim!=4 or image.shape[1]!=self.config.in_channels or min(image.shape[-2:])<32:
            raise ValueError('Expected configured BCHW input, sides>=32')
        h,w=image.shape[-2:]
        image=F.pad(image,(0,(-w)%32,0,(-h)%32))
        texture=self.gfp(image)
        features=self.mfe(texture) if self.config.use_mfe else texture
        features=self.sfg(features) if self.config.use_sfg else features
        feature=self.bom(features,texture) if self.config.use_bom else features[0]
        logits=F.interpolate(self.head(feature),size=image.shape[-2:],mode='bilinear',align_corners=False)[:,:,:h,:w]
        return {'logits':logits}
