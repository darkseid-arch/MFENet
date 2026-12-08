"""Pair images/masks and hold out validation groups from an existing training split."""
import argparse
import json
import os
from pathlib import Path
import random
import re


def write(rows,path):
    path=Path(path).resolve();path.parent.mkdir(parents=True,exist_ok=True)
    result=[]
    for row in rows:
        row=dict(row)
        for key in ('image','mask'):
            try:value=os.path.relpath(row[key],path.parent)
            except ValueError:value=str(Path(row[key]).resolve())
            row[key]=value.replace('\\','/')
        result.append(row)
    path.write_text(json.dumps(result,indent=2),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    m=sub.add_parser('manifest');m.add_argument('--images',required=True);m.add_argument('--masks',required=True)
    m.add_argument('--image-glob',default='**/*.jpg');m.add_argument('--mask-extension',default='.png')
    m.add_argument('--mask-suffix',default='');m.add_argument('--group-regex');m.add_argument('--output',required=True)
    v=sub.add_parser('holdout');v.add_argument('--train',required=True);v.add_argument('--test',required=True)
    v.add_argument('--val-fraction',type=float,default=.1);v.add_argument('--seed',type=int,default=42);v.add_argument('--output',required=True)
    args=parser.parse_args()
    from mfenet.data import load_manifest,assert_disjoint
    if args.command=='manifest':
        images,masks=Path(args.images).resolve(),Path(args.masks).resolve();rows=[]
        for image in sorted(images.glob(args.image_glob)):
            if not image.is_file():continue
            relative=image.relative_to(images);mask=masks/relative.parent/(image.stem+args.mask_suffix+args.mask_extension)
            if not mask.is_file():raise FileNotFoundError(mask)
            match=re.search(args.group_regex,relative.as_posix()) if args.group_regex else None
            if args.group_regex and (match is None or match.lastindex is None):raise ValueError('group-regex needs a source-scene capture')
            rows.append({'image':str(image),'mask':str(mask),'group':match[1] if match else image.stem})
        if not rows:raise ValueError('No paired files')
        write(rows,args.output);load_manifest(args.output)
    else:
        if not 0<args.val_fraction<1:raise ValueError('Validation fraction must be between zero and one')
        train,test=load_manifest(args.train),load_manifest(args.test);assert_disjoint(train,test)
        groups=sorted({r['group'] for r in train})
        if len(groups)<2:raise ValueError('At least two original training groups required')
        random.Random(args.seed).shuffle(groups);n=min(len(groups)-1,max(1,round(len(groups)*args.val_fraction)))
        held=set(groups[:n]);val=[r for r in train if r['group'] in held];train=[r for r in train if r['group'] not in held]
        assert_disjoint(train,val,test)
        for name,rows in (('train',train),('val',val),('test',test)):write(rows,Path(args.output)/(name+'.json'))
    print(Path(args.output).resolve())


if __name__=='__main__':main()
