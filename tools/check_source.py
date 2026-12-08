"""Standard-library static verification; no model, torch or dataset execution."""
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import struct
from urllib.parse import unquote


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',default='SOURCE_CHECKS.json');args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    sources=sorted(root.rglob('*.py'));trees={p:ast.parse(p.read_text(encoding='utf-8'),filename=str(p)) for p in sources}
    for path,tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node,ast.ImportFrom):continue
            if node.level:
                directory=path.parent
                for _ in range(node.level-1):directory=directory.parent
                target=directory.joinpath(*(node.module or '').split('.'))
            elif node.module and (node.module.startswith('mfenet') or node.module=='gpu_runtime'):
                target=root.joinpath(*node.module.split('.'))
            else:continue
            assert target.with_suffix('.py').is_file() or (target/'__init__.py').is_file(),(path,node.lineno,target)
    model=trees[root/'mfenet/model.py']
    fields={n.target.id for cls in model.body if isinstance(cls,ast.ClassDef) and cls.name=='ModelConfig'
            for n in cls.body if isinstance(n,ast.AnnAssign)}
    profiles=['gpu_config.json',*[f'configs/{name}.json' for name in ('orssd','eorssd','orsi4199')]]
    for name in profiles:
        cfg=json.loads((root/name).read_text(encoding='utf-8'));m,d,t,v=[cfg[k] for k in ('model','data','training','validation')]
        assert not set(m)-fields and len(m['widths'])==6 and min(m['widths'])>=8
        assert m['in_channels']==len(d['channels']) and d['num_classes']==2 and len(d['class_names'])==2
        assert min(m['ram_steps'],m['boundary_stacks'])>=1 and m['feature_channels']>=8
        assert min(t['epochs'],t['batch_size'])>0 and t['workers']>=0 and t['lr']>0 and 0<t['decay_gamma']<=1
        assert t['ssim_window']>0 and t['ssim_window']%2==1 and len(t['loss_weights'])==3
        assert 0<=v['overlap']<v['size'] and d['crop_size']>=32
        assert bool(d['val'])==t['select_best']
        fg,bg,void=map(set,(d['foreground_values'],d['background_values'],d['ignore_values']))
        assert fg and bg and not(fg&bg or fg&void or bg&void) and 255 in fg
    links=0
    for p in root.rglob('*.md'):
        for match in re.finditer(r'\[[^\]]*\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
            href=match[1].strip('<>')
            if '://' in href or href.startswith('#'):continue
            assert (p.parent/unquote(href.split('#')[0])).exists(),(p,href)
            links+=1
    html=(root/'demo.html').read_text(encoding='utf-8')
    match=re.search(r'<script id="demo-data" type="application/json">(.*?)</script>',html,re.S);assert match
    payload=json.loads(match[1]);assert payload==json.loads((root/'assets/demo_payload.json').read_text(encoding='utf-8'))
    provenance=json.loads((root/'assets/real_imagery/provenance.json').read_text(encoding='utf-8'))
    assert len(payload['samples'])==len(provenance['samples'])==6 and provenance['figure']==8 and provenance['pdf_page']==9
    for sample,record in zip(payload['samples'],provenance['samples']):
        assert sample['id']==record['id'] and sample['prediction'] is None
        for key in ('image','reference'):
            raw=base64.b64decode(sample[key].split(',',1)[1],validate=True)
            assert raw==(root/record[key]['path']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==record[key]['sha256']
            assert raw[:8]==b'\x89PNG\r\n\x1a\n' and struct.unpack('>II',raw[16:24])==(177,177)
    assert 'No model prediction loaded' in html and 'reference-canvas' in html and 'fetch(' not in html
    assert all(term not in html for term in ('SSS-DMDCNet','Figure 9','sonar','DMDC','TSOM'))
    for p in root.rglob('*'):
        if p.is_file() and p.suffix in ('.py','.md','.json','.html','.cff','.txt'):
            assert not re.search('[\u4e00-\u9fff\ufffd]',p.read_text(encoding='utf-8')),('Non-English/replacement text',p)
    result={'status':'passed','mode':'static_only','python_sources':len(sources),'training_profiles':len(profiles),
            'local_markdown_links':links,'real_image_reference_pairs':6,'default_predictions':0,
            'checks':['Python AST','repository imports','configuration/model fields','label and split invariants',
                      'local links','embedded image/reference byte hashes and dimensions','English text'],
            'model_imported':False,'model_executed':False,'gpu_probed':False,'runtime_checks':'supplied_not_executed'}
    output=Path(args.output);output=output if output.is_absolute() else root/output
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
