"""Paper modules: spatial perception, mixed enhancement and semantic guidance."""
import torch
from torch import nn
from torch.nn import functional as F


def resize(x, reference):
    return F.interpolate(x, size=reference.shape[-2:], mode='bilinear', align_corners=False)


class Conv(nn.Sequential):
    def __init__(self, source, target, kernel=3, dilation=1):
        super().__init__(nn.Conv2d(source,target,kernel,padding=kernel//2*dilation,dilation=dilation,bias=False),
                         nn.BatchNorm2d(target),nn.ReLU(inplace=False))


class Residual(nn.Module):
    def __init__(self, source, target):
        super().__init__()
        self.first=Conv(source,target)
        self.second=nn.Sequential(nn.Conv2d(target,target,3,padding=1,bias=False),nn.BatchNorm2d(target))
        self.skip=nn.Conv2d(source,target,1) if source!=target else nn.Identity()

    def forward(self,x):
        return F.relu(self.second(self.first(x))+self.skip(x))


class SpatialPerception(nn.Module):
    """Figure 3: ordinary 1x1 and atrous 3x3 rates 3,5,7."""
    def __init__(self, channels):
        super().__init__()
        hidden=max(8,channels//4)
        self.branches=nn.ModuleList([Conv(channels,hidden,1),*[Conv(channels,hidden,3,r) for r in (3,5,7)]])
        self.output=Conv(4*hidden,channels,1)

    def forward(self,x):
        return self.output(torch.cat([branch(x) for branch in self.branches],1))


class ResidualChannelAttention(nn.Module):
    """Equations 4-6, using the prose's GAP descriptor."""
    def __init__(self,channels,reduction=16):
        super().__init__()
        self.gate=nn.Sequential(nn.Conv2d(channels,max(4,channels//reduction),1),nn.LeakyReLU(.1),
                                nn.Conv2d(max(4,channels//reduction),channels,1),nn.Sigmoid())

    def forward(self,x):
        return x+x*self.gate(x.mean((-2,-1),keepdim=True))


class ResidualSpatialAttention(nn.Module):
    """Equations 7-9 with explicit C->1->C projections to resolve shapes."""
    def __init__(self,channels):
        super().__init__()
        self.reduce=nn.Conv2d(channels,1,7,padding=3)
        self.expand=nn.Conv2d(1,channels,1)

    def forward(self,x):
        return torch.sigmoid(x+F.leaky_relu(self.expand(self.reduce(x).sigmoid()),.1))


class MixedFeatureEnhancement(nn.Module):
    def __init__(self,channels,levels=6):
        super().__init__()
        self.channel=nn.ModuleList([ResidualChannelAttention(channels) for _ in range(levels)])
        self.spatial=nn.ModuleList([ResidualSpatialAttention(channels) for _ in range(levels)])

    def forward(self,features):
        channel=[]
        for i,(x,block) in enumerate(zip(features,self.channel)):
            channel.append(block(x if i==0 else x+resize(channel[-1],x)))
        result=[None]*len(features)
        for i in range(len(features)-1,-1,-1):
            x=channel[i] if i==len(features)-1 else channel[i]+resize(result[i+1],channel[i])
            result[i]=self.spatial[i](x)
        return result


class SqueezeExcitation(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.gate=nn.Sequential(nn.Conv2d(channels,max(4,channels//16),1),nn.ReLU(),
                                nn.Conv2d(max(4,channels//16),channels,1),nn.Sigmoid())

    def forward(self,x):
        return x*self.gate(x.mean((-2,-1),keepdim=True))


class MultiscaleFeatures(nn.Module):
    def __init__(self,channels):
        super().__init__()
        hidden=max(8,channels//4)
        self.select=SqueezeExcitation(channels)
        self.reduce=Conv(channels,hidden,1)
        self.branches=nn.ModuleList([nn.Sequential(Conv(hidden,hidden,1),Conv(hidden,hidden,3))]+
            [nn.Sequential(Conv(hidden,hidden,k),Conv(hidden,hidden,1),Conv(hidden,hidden,3,k)) for k in (3,5,7)])
        self.fuse=Conv(hidden*4,channels,1)

    def forward(self,x):
        x=self.reduce(self.select(x))
        return self.fuse(torch.cat([branch(x) for branch in self.branches],1))


class RecurrentAttention(nn.Module):
    """Equations 10-15: spatial softmax, tanh hidden state and sigmoid memory."""
    def __init__(self,channels,steps=3):
        super().__init__()
        if steps<1:raise ValueError('RAM steps must be positive')
        self.steps=steps
        self.wa,self.ua=nn.Conv2d(channels,channels,3,padding=1),nn.Conv2d(channels,channels,3,padding=1,bias=False)
        self.va=nn.Conv2d(channels,1,1,bias=False)
        self.wh,self.uh=nn.Conv2d(channels,channels,3,padding=1,bias=False),nn.Conv2d(channels,channels,3,padding=1,bias=False)
        self.vo=nn.Conv2d(channels,channels,1)

    def forward(self,x,hidden=None):
        hidden=torch.zeros_like(x) if hidden is None else resize(hidden,x)
        projected=self.wa(x)
        for _ in range(self.steps):
            score=self.va(torch.tanh(projected+self.ua(hidden)))
            attention=score.float().flatten(2).softmax(-1).reshape_as(score).to(x.dtype)
            hidden=torch.tanh(self.wh(x*attention)+self.uh(hidden))
        memory=self.vo(hidden).sigmoid()
        return x+x*memory,hidden


class ProgressiveFeatureFusion(nn.Module):
    """Equations 16-18; parallel atrous high-level path and axial strip context."""
    def __init__(self,channels):
        super().__init__()
        hidden=max(8,channels//3)
        self.atrous=nn.ModuleList([Conv(channels,hidden,3,r) for r in (1,3,5)])
        self.high=Conv(3*hidden,channels,1)
        self.low=Conv(channels,channels,1)
        self.strip=Conv(2*channels,channels,1)
        self.norm=Conv(channels,channels,1)
        self.extract=Conv(channels,channels,3)
        self.weight=nn.Conv2d(channels,channels,1)

    def forward(self,low,high):
        high=resize(high,low)
        high=self.high(torch.cat([branch(high) for branch in self.atrous],1))
        horizontal=high.mean(-1,keepdim=True).expand_as(high)
        vertical=high.mean(-2,keepdim=True).expand_as(high)
        context=self.norm(self.strip(torch.cat((horizontal,vertical),1)))
        return self.extract(self.low(low)+high)*self.weight(context)


class SemanticFeatureGuidance(nn.Module):
    def __init__(self,channels,steps=3):
        super().__init__()
        self.multiscale=nn.ModuleList([MultiscaleFeatures(channels) for _ in range(6)])
        self.recurrent=nn.ModuleList([RecurrentAttention(channels,steps) for _ in range(6)])
        self.fuse=nn.ModuleList([ProgressiveFeatureFusion(channels) for _ in range(5)])

    def forward(self,features):
        memory=None;refined=[]
        for x,msf,ram in zip(features,self.multiscale,self.recurrent):
            x,memory=ram(msf(x),memory);refined.append(x)
        output=[None]*6;output[5]=refined[5]
        for i in range(4,-1,-1):output[i]=self.fuse[i](refined[i],output[i+1])
        return output
