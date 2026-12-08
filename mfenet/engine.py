"""Single-device SGD training, complete epoch checkpoints and held-out SOD metrics."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from gpu_runtime import Precision,require_device,floats
from .model import MFENet
from .data import SegmentationDataset,load_manifest,assert_disjoint,read_image,read_label
from .inference import predict
from .losses import cascade_loss


def load_config(path):
    path=Path(path).resolve();cfg=json.loads(path.read_text(encoding='utf-8'))
    for key in ('train','val','test'):
        if cfg['data'].get(key):cfg['data'][key]=str((path.parent/cfg['data'][key]).resolve())
    cfg['training']['output']=str((path.parent/cfg['training']['output']).resolve())
    if cfg['data']['num_classes']!=2 or len(cfg['data']['channels'])!=cfg['model']['in_channels']:
        raise ValueError('MFENet uses binary masks and configured input bands')
    return cfg


def read_checkpoint(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def make_model(saved,device):
    model=MFENet(saved['model_config']).to(device)
    model.load_state_dict(saved['model'],strict=True)
    return model


def seed_worker(worker_id):
    seed=torch.initial_seed()%2**32;random.seed(seed);np.random.seed(seed)


def rng_state(generator):
    state=np.random.get_state()
    return {'python':random.getstate(),'numpy':(state[0],state[1].tolist(),state[2],state[3],state[4]),
            'torch':torch.get_rng_state(),'loader':generator.get_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state,generator,device):
    random.setstate(state['python']);n=state['numpy']
    np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(state['torch']);generator.set_state(state['loader'])
    if device.type=='cuda':
        if len(state['cuda'])!=torch.cuda.device_count():raise ValueError('Resume requires the same visible CUDA count')
        torch.cuda.set_rng_state_all(state['cuda'])


def save(state,path):
    path=Path(path);temporary=path.with_suffix('.tmp')
    torch.save(state,temporary);os.replace(temporary,path)


def evaluate(model,manifest,data,precision,size=256,mode='resize',overlap=64,normalize=True):
    from .metrics import SaliencyMetrics
    meter=SaliencyMetrics(normalize=normalize)
    model.eval()
    for row in load_manifest(manifest):
        image=read_image(row['image'],data['channels'],data['image_scale'])
        target=read_label(row['mask'],data)
        if image.shape[-2:]!=target.shape:raise ValueError('Input/label dimensions differ')
        if (target==data['ignore_index']).any():raise ValueError('SOD structural metrics require fully annotated evaluation masks')
        probability=predict(model,image,precision,size,mode,overlap)[0].numpy()
        meter.update(probability,target.numpy().astype(bool))
    summary,curves=meter.results()
    return {'summary':summary,'curves':curves,'manifest':str(manifest),'images':len(meter.raw_mae),
            'mode':mode,'size':size,'overlap':overlap,'metric_normalize':normalize,
            'metric_protocol':'PySODMetrics 1.7.1; per-image aggregation; beta^2=.3; also report unnormalized MAE_raw'}


def train(config_path,device_name='cuda:0',resume=None,precision_override=None,epochs=None,batch_size=None,output_override=None):
    cfg=load_config(config_path);data,options=cfg['data'],cfg['training']
    if epochs is not None:options['epochs']=epochs
    if batch_size is not None:options['batch_size']=batch_size
    if precision_override:options['precision']=precision_override
    if min(options['epochs'],options['batch_size'])<1 or options['workers']<0:raise ValueError('Invalid epoch/batch/worker counts')
    if options['lr']<=0 or not 0<options['decay_gamma']<=1 or options['hold_epochs']<0:raise ValueError('Invalid learning-rate schedule')
    if not 0<=options.get('momentum',.9)<1 or options.get('weight_decay',0)<0:raise ValueError('Invalid SGD settings')
    splits=[load_manifest(data['train'])]
    if data.get('val'):splits.append(load_manifest(data['val']))
    if data.get('test'):splits.append(load_manifest(data['test']))
    if options.get('select_best',True) and not data.get('val'):raise ValueError('Best-checkpoint selection needs a separate validation split')
    assert_disjoint(*splits)
    output=Path(output_override or options['output']).resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'last.pt').exists() and not resume:raise FileExistsError('Use --resume or a new output directory')
    options['output']=str(output)
    device=require_device(device_name);seed=int(options['seed'])
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    generator=torch.Generator().manual_seed(seed)
    precision=Precision(device,options['precision']);model=MFENet(cfg['model']).to(device)
    optimizer=torch.optim.SGD(model.parameters(),lr=options['lr'],momentum=options.get('momentum',.9),weight_decay=options.get('weight_decay',0))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda epoch:options['decay_gamma']**max(0,epoch-options['hold_epochs']+1))
    start,best=0,float('inf')
    if resume:
        saved=read_checkpoint(resume)
        if json.dumps(saved['model_config'],sort_keys=True)!=json.dumps(asdict(model.config),sort_keys=True):raise ValueError('Resume architecture changed')
        if saved['split_entries']!=splits:raise ValueError('Resume split entries changed')
        old= saved['config']
        if old['data']!=data or old.get('validation')!=cfg.get('validation'):raise ValueError('Resume data/evaluation settings changed')
        for key,value in options.items():
            if key!='output' and old['training'].get(key)!=value:raise ValueError('Resume training setting changed: '+key)
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        precision.restore(saved);restore_rng(saved['rng'],generator,device)
        start,best=saved['epoch']+1,saved['best_raw_mae']
    dataset=SegmentationDataset(data['train'],data,training=True)
    loader=DataLoader(dataset,batch_size=options['batch_size'],shuffle=True,num_workers=options['workers'],
                      generator=generator,worker_init_fn=seed_worker,pin_memory=device.type=='cuda',persistent_workers=False)
    (output/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    val=cfg['validation']
    for epoch in range(start,options['epochs']):
        model.train();begin=time.monotonic();totals={'loss':0.,'classification':0.,'ssim':0.,'mse':0.};count=0
        for image,target,_ in loader:
            image,target=image.to(device,non_blocking=True),target.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with precision.autocast():prediction=model(image)
            loss,parts=cascade_loss(floats(prediction),target,options['ssim_window'],data['ignore_index'],options['loss_weights'])
            precision.backward_step(loss,optimizer,model.parameters(),options.get('clip_grad',1.))
            for key,value in {'loss':float(loss.detach()),**parts}.items():totals[key]+=value*len(image)
            count+=len(image)
        result=evaluate(model,data['val'],data,precision,val['size'],val['mode'],val['overlap'],val['metric_normalize']) if data.get('val') else None
        improved=False
        if result is not None and options.get('select_best',True):
            score=result['summary']['MAE_raw'];improved=score<best;best=min(best,score)
        used_lr=optimizer.param_groups[0]['lr'];scheduler.step()
        state={'model':model.state_dict(),'model_config':asdict(model.config),'config':cfg,'split_entries':splits,
               'epoch':epoch,'best_raw_mae':best,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
               'rng':rng_state(generator),**precision.state()}
        save(state,output/'last.pt')
        if improved:save(state,output/'best.pt')
        record={'epoch':epoch+1,'train':{k:v/max(1,count) for k,v in totals.items()},'lr':used_lr,
                'seconds':time.monotonic()-begin,'validation':result['summary'] if result else None}
        with (output/'history.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
    return output
