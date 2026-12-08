"""Target-machine numerical checks; not executed during source preparation."""
import argparse
import io
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from gpu_runtime import Precision,require_device
from mfenet.model import MFENet
from mfenet.blocks import RecurrentAttention
from mfenet.losses import cascade_loss
from mfenet.labels import decode_label
from mfenet.inference import predict
from mfenet.metrics import SaliencyMetrics
from mfenet.data import assert_disjoint


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--device',default='cuda:0');args=parser.parse_args()
    device=require_device(args.device);torch.manual_seed(3)
    config={'widths':[8,8,16,16,24,24],'feature_channels':8,'ram_steps':2,'boundary_stacks':1}
    model=MFENet(config).to(device).train()
    image=torch.rand(2,3,65,73,device=device);target=torch.randint(0,2,(2,65,73),device=device)
    target[:,:3]=255
    output=model(image);assert output['logits'].shape==(2,1,65,73)
    loss,parts=cascade_loss(output,target,ssim_window=5)
    assert torch.isfinite(loss) and loss>0 and all(np.isfinite(v) for v in parts.values())
    loss.backward()
    for prefix in ('gfp.','mfe.','sfg.','bom.','head.'):
        gradients=[p.grad for n,p in model.named_parameters() if n.startswith(prefix)]
        assert gradients and all(g is not None and torch.isfinite(g).all() for g in gradients),prefix
    for value in (0,1):
        logits=torch.randn(2,1,17,19,device=device,requires_grad=True)
        one_class=torch.full((2,17,19),value,device=device,dtype=torch.long)
        value_loss,_=cascade_loss({'logits':logits},one_class,ssim_window=5)
        assert torch.isfinite(value_loss);value_loss.backward();assert torch.isfinite(logits.grad).all()
    a=torch.randn(1,1,17,19,device=device,requires_grad=True);y=torch.randint(0,2,(1,17,19),device=device);y[:,:5]=255
    b=a.detach().clone();b[:,:,:5]+=30
    la,_=cascade_loss({'logits':a},y,ssim_window=5);lb,_=cascade_loss({'logits':b},y,ssim_window=5)
    assert torch.allclose(la,lb,atol=1e-6)
    void,_=cascade_loss({'logits':a},torch.full_like(y,255));assert void.item()==0
    void.backward();assert a.grad is not None and a.grad.abs().sum()==0
    binary=decode_label(np.array([[0,1,255]],dtype=np.uint8),{'num_classes':2,'label_mode':'binary','ignore_values':[]})
    assert binary.tolist()==[[0,1,1]]
    ram=RecurrentAttention(8,2).to(device)
    x=torch.rand(2,8,9,11,device=device)
    score=ram.va(torch.tanh(ram.wa(x)+ram.ua(torch.zeros_like(x))))
    assert torch.allclose(score.flatten(2).softmax(-1).sum(-1),torch.ones(2,1,device=device),atol=1e-6)
    model.eval();buffer=io.BytesIO();torch.save(model.state_dict(),buffer);buffer.seek(0)
    copied=MFENet(config).to(device).eval();copied.load_state_dict(torch.load(buffer,map_location=device,weights_only=True))
    with torch.no_grad():assert torch.allclose(model(image)['logits'],copied(image)['logits'],atol=1e-6)
    p=predict(model,torch.rand(3,47,53),Precision(device,'fp32'),size=32,mode='tile',overlap=8)
    assert p.shape==(1,47,53) and torch.isfinite(p).all() and p.min()>=0 and p.max()<=1
    gt=np.zeros((16,16),dtype=bool);gt[4:12,4:12]=True
    perfect=SaliencyMetrics(normalize=False);perfect.update(gt.astype(np.float32),gt);metrics,_=perfect.results()
    assert metrics['MAE_raw']==0 and abs(metrics['Smeasure']-1)<1e-6
    try:assert_disjoint([{'group':'same','image':'a','mask':'b'}],[{'group':'same','image':'c','mask':'d'}])
    except ValueError:pass
    else:raise AssertionError('Scene leakage was not rejected')
    print('Passed target-machine MFENet numerical checks on',device)


if __name__=='__main__':main()
