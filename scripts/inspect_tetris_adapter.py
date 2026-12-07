"""CPU-only LoRA update spectra and development-set diagnostics; no causal claims.

Uses NumPy already present in the project environment. Reads local safetensors
arrays directly so inspecting a small low-rank update requires no torch/base model.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import struct
import numpy as np


def tensor_reader(path):
    with path.open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0]
        header=json.loads(f.read(size))
    def read(key):
        entry=header[key];start,end=entry['data_offsets'];dtype=entry['dtype']
        types={'F32':'<f4','F16':'<f2','BF16':'<u2'}
        if dtype not in types:raise ValueError(dtype)
        result=np.memmap(path,dtype=types[dtype],mode='r',offset=8+size+start,shape=tuple(entry['shape']))
        assert result.nbytes==end-start
        if dtype=='BF16':return (result.astype(np.uint32)<<16).view(np.float32)
        return np.asarray(result,dtype=np.float32)
    return header,read


def spectrum(a,b,scale):
    # BA = Qb (Rb Ra^T) Qa^T: singular values from a rank x rank core.
    _,ra=np.linalg.qr(a.T,mode='reduced')
    _,rb=np.linalg.qr(b,mode='reduced')
    return np.linalg.svd(rb@ra.T,compute_uv=False)*abs(scale)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();adapter=args.run/'adapter'
    config=json.loads((adapter/'adapter_config.json').read_text())
    assert not config.get('use_dora') and not config.get('use_rslora')
    assert not config.get('rank_pattern') and not config.get('alpha_pattern')
    scale=config['lora_alpha']/config['r']
    path=adapter/'adapter_model.safetensors';header,read=tensor_reader(path)
    modules=[]
    for key in sorted(header):
        if not key.endswith('.lora_A.weight'):continue
        prefix=key.removesuffix('.lora_A.weight')
        a=read(key);b=read(prefix+'.lora_B.weight')
        singular=spectrum(a,b,scale).astype(float);energy=singular**2;total=float(energy.sum())
        modules.append({'module':prefix,'layer':int(re.search(r'layers\.(\d+)',prefix)[1]),
            'a_shape':list(a.shape),'b_shape':list(b.shape),'singular_values':singular.tolist(),
            'update_frobenius':float(np.sqrt(total)),
            'update_rms':float(np.sqrt(total/(a.shape[1]*b.shape[0]))),
            'stable_rank':float(total/energy[0]) if total else 0,
            'rank90':int(np.searchsorted(np.cumsum(energy),.9*total)+1) if total else 0})
    layers=defaultdict(float)
    for m in modules:layers[m['layer']]+=m['update_frobenius']**2
    rows={r['id']:r for r in map(json.loads,(args.data/'dev.jsonl').read_text().splitlines())}
    predictions=json.loads((args.run/'dev-predictions.json').read_text())
    groups=defaultdict(list)
    for pred in predictions:
        row=rows[pred['id']];board=row['board'];height=len(board)-next((i for i,r in enumerate(board) if any(r)),len(board))
        for group in ('all','piece:'+row['piece'],'height:'+('0-4' if height<=4 else '5-7' if height<=7 else '8-10')):
            groups[group].append(pred)
    dev={k:{'n':len(v),'teacher_tie_accuracy':sum(p['tie_correct'] for p in v)/len(v),
        'top_out_rate':sum(p['top_out'] for p in v)/len(v)} for k,v in sorted(groups.items())}
    result={'adapter_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'method':'exact nonzero singular values of scaled LoRA BA via reduced QR; no base weights loaded',
        'limits':['Update magnitude is not causal importance or knowledge.',
                  'Stable rank is update geometry, not number of learned concepts.',
                  'No activation probes or interventions have been run in this report.',
                  'Development subgroups are small; do not optimize from their ranking alone.'],
        'modules':modules,'summary':{'module_count':len(modules),'layers':len(layers),
            'vision_lora_modules':sum('visual' in m['module'] for m in modules),
            'median_stable_rank':float(np.median([m['stable_rank'] for m in modules])),
            'median_rank90':float(np.median([m['rank90'] for m in modules]))},
        'layer_update_squared_frobenius':dict(sorted(layers.items())), 'development':dev}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'summary':result['summary'],'development':dev},indent=2))


if __name__=='__main__':main()
