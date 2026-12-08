"""MFENet training, original-size SOD evaluation and saliency prediction."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    sub=parser.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train');t.add_argument('--config',default='gpu_config.json');t.add_argument('--resume')
    t.add_argument('--epochs',type=int);t.add_argument('--batch-size',type=int);t.add_argument('--output')
    e=sub.add_parser('evaluate');e.add_argument('--checkpoint',required=True);e.add_argument('--manifest',required=True)
    e.add_argument('--output',default='artifacts/evaluation.json');e.add_argument('--no-metric-normalize',action='store_true')
    p=sub.add_parser('predict');p.add_argument('--checkpoint',required=True);p.add_argument('--image',required=True)
    p.add_argument('--output',default='artifacts/prediction');p.add_argument('--threshold',type=float,default=.5)
    for command in (t,e,p):
        command.add_argument('--device',default='cuda:0');command.add_argument('--precision',choices=['fp32','fp16','bf16'])
    for command in (e,p):
        command.add_argument('--mode',choices=['resize','tile'],default='resize');command.add_argument('--size',type=int,default=256)
        command.add_argument('--overlap',type=int,default=64)
    args=parser.parse_args()
    from mfenet.engine import train,read_checkpoint,make_model,evaluate
    from gpu_runtime import require_device,Precision
    if args.command=='train':
        print(train(args.config,args.device,args.resume,args.precision,args.epochs,args.batch_size,args.output));return
    saved=read_checkpoint(args.checkpoint);device=require_device(args.device);model=make_model(saved,device)
    precision=Precision(device,args.precision or saved['precision']);data=saved['config']['data']
    if args.command=='evaluate':
        from mfenet.data import load_manifest,assert_disjoint
        assert_disjoint(saved['split_entries'][0],load_manifest(args.manifest))
        result=evaluate(model,args.manifest,data,precision,args.size,args.mode,args.overlap,not args.no_metric_normalize)
        output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(result['summary'],indent=2))
    else:
        from mfenet.data import read_image
        from mfenet.inference import predict,save_prediction
        image=read_image(args.image,data['channels'],data['image_scale'])
        probability=predict(model,image,precision,args.size,args.mode,args.overlap)
        save_prediction(image,probability,args.output,args.threshold)
        metadata={'image':str(Path(args.image).resolve()),'checkpoint':str(Path(args.checkpoint).resolve()),
                  'mode':args.mode,'size':args.size,'overlap':args.overlap,'threshold':args.threshold}
        (Path(args.output)/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        print(Path(args.output).resolve())


if __name__=='__main__':main()
