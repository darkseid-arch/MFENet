"""Original-size inference with CPU accumulation and explicit CUDA tiles."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

def positions(length, size, stride):
    if length <= size:
        return [0]
    result = list(range(0, length-size+1, stride))
    if result[-1] != length-size:
        result.append(length-size)
    return result


def probabilities(logits):
    result = logits.float().sigmoid().cpu()
    if not torch.isfinite(result).all():
        raise FloatingPointError('Nonfinite predictions; inspect the checkpoint or retry with fp32')
    return result


@torch.no_grad()
def predict(model, image, precision, size=256, mode='resize', overlap=64):
    if size < 32 or image.ndim != 3 or not 0 <= overlap < size:
        raise ValueError('Use CHW images, size>=32 and 0<=overlap<size')
    model.eval()
    device = next(model.parameters()).device
    # Large images and accumulators stay on CPU; only one tile enters the GPU.
    image = image.detach().cpu()
    h, w = image.shape[-2:]
    if mode == 'resize':
        tensor = F.interpolate(image[None], size=(size, size), mode='bilinear', align_corners=False).to(device)
        with precision.autocast():
            logits = model(tensor)['logits']
        return F.interpolate(probabilities(logits), size=(h, w), mode='bilinear', align_corners=False)[0]
    if mode != 'tile':
        raise ValueError('Inference mode must be tile or resize')
    padded = F.pad(image, (0, max(0, size-w), 0, max(0, size-h)))
    result = torch.zeros(1, *padded.shape[-2:], dtype=torch.float32)
    weights = torch.zeros(1, *padded.shape[-2:])
    axis = torch.hann_window(size, periodic=False).clamp_min(.02)
    blend = axis[:, None]*axis[None, :]
    for top in positions(padded.shape[-2], size, size-overlap):
        for left in positions(padded.shape[-1], size, size-overlap):
            tile = padded[:, top:top+size, left:left+size][None].to(device)
            with precision.autocast():
                logits = model(tile)['logits']
            prob = probabilities(logits)[0]
            result[:, top:top+size, left:left+size] += prob*blend
            weights[:, top:top+size, left:left+size] += blend
    return (result / weights.clamp_min(1e-8))[:, :h, :w]


def save_prediction(image, probabilities, output, threshold=.5):
    if not 0<=threshold<=1:raise ValueError('Threshold must be in [0,1]')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    p=probabilities.detach().cpu().numpy()[0]
    np.save(output/'probability.npy',p.astype(np.float32))
    Image.fromarray(np.rint(p*255).astype(np.uint8)).save(output/'saliency.png')
    Image.fromarray((p>=threshold).astype(np.uint8)*255).save(output/'mask.png')
    heat=np.stack((p,np.clip(1-2*np.abs(p-.5),0,1),1-p),-1)
    Image.fromarray(np.rint(heat*255).astype(np.uint8)).save(output/'heatmap.png')
    visual=image.detach().cpu().numpy().transpose(1,2,0)
    if visual.shape[-1]==1:visual=np.repeat(visual,3,-1)
    visual=visual[...,:3].clip(0,1)
    Image.fromarray(np.rint(visual*255).astype(np.uint8)).save(output/'input.png')
    overlay=visual*(1-.55*p[...,None])+heat*.55*p[...,None]
    Image.fromarray(np.rint(overlay.clip(0,1)*255).astype(np.uint8)).save(output/'overlay.png')
