"""Boundary-aware cross refinement, hybrid dilation and global boundary fusion."""
import torch
from torch import nn
from .blocks import Conv,resize


class BoundaryAware(nn.Module):
    def __init__(self,channels,stacks=2):
        super().__init__()
        self.saliency=nn.ModuleList([Conv(channels*2,channels) for _ in range(stacks)])
        self.edge=nn.ModuleList([Conv(channels,channels) for _ in range(stacks)])

    def forward(self,saliency,edge,high):
        high=resize(high,edge)
        for f,g in zip(self.saliency,self.edge):
            saliency,edge=saliency+f(torch.cat((saliency,edge),1)),edge+g(edge*high)
        return saliency,edge


class BoundaryRefinement(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.input=Conv(channels,channels)
        self.hybrid=nn.ModuleList([Conv(channels,channels,3,r) for r in (1,2,5)])
        self.fuse=Conv(channels*3,channels,1)

    def forward(self,x):
        y=self.input(x)
        return x+self.fuse(torch.cat([branch(y) for branch in self.hybrid],1))


class BoundaryFusion(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.low,self.high=Conv(channels,channels,1),Conv(channels,channels,1)
        self.global_mask=nn.Conv2d(channels,channels,1)
        self.low_mask,self.high_mask=nn.Conv2d(channels,channels,1),nn.Conv2d(channels,channels,1)
        self.streams=nn.ModuleList([Conv(channels,channels) for _ in range(3)])
        self.local_fuse,self.global_fuse=Conv(channels*3,channels,1),Conv(channels*3,channels,1)

    def forward(self,low,high):
        high=resize(high,low)
        global_context=low.mean((-2,-1),keepdim=True).expand_as(low)
        mg=self.low(low)*self.global_mask(global_context).sigmoid()
        ml=self.high(high)*self.low_mask(low).sigmoid()
        mh=self.low(low)*self.high_mask(high).sigmoid()
        local=torch.cat([block(x) for block,x in zip(self.streams,(mg,ml,mh))],1)
        return self.local_fuse(local)+self.global_fuse(torch.cat((global_context,low,high),1))


class BoundaryOptimization(nn.Module):
    def __init__(self,channels,stacks=2):
        super().__init__()
        self.seed=nn.ModuleList([Conv(channels,channels) for _ in range(6)])
        self.aware=nn.ModuleList([BoundaryAware(channels,stacks) for _ in range(6)])
        self.refine=nn.ModuleList([BoundaryRefinement(channels) for _ in range(6)])
        self.fuse=nn.ModuleList([BoundaryFusion(channels) for _ in range(6)])

    def forward(self,saliency,texture):
        region=[];edges=[]
        for i in range(6):
            high=saliency[min(i+1,5)]
            s,e=self.aware[i](saliency[i],self.seed[i](texture[i]),high)
            region.append(s);edges.append(self.refine[i](e))
        fused=[None]*6
        for i in range(5,-1,-1):
            fused[i]=region[i]+self.fuse[i](edges[i],edges[i] if i==5 else fused[i+1])
        return fused[0]
