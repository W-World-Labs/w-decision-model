"""Development-only LoRA interventions and controlled linear board probes.

Interventions keep the co-adapted decision head fixed. They are not a separately
trained head-only baseline. Mean-token probes establish decodability, not use.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image
from mind_decision import DecisionModel
import torch
from tetris_game import STATE, value, teacher

DATA=Path(os.environ.get('DECISION_DATA','/content/tetris-data'))
OUT=Path(os.environ.get('INSPECTION_OUTPUT','/content/tetris-inspection'))
LAYERS=(7,15,23,31)


def predict(model,processor,questions,image):
    return DecisionModel.predict(model,processor,STATE,questions,images=[image])['move']


def score(model,processor,rows,stage):
    records=[]
    for row in rows:
        pred=predict(model,processor,row['questions'],Image.open(DATA/row['image']).convert('RGB'))
        chosen=value(row['board'],row['piece'],row['mapping'][pred['answer']])
        best=value(row['board'],row['piece'],teacher(row['board'],row['piece']))
        records.append({'id':row['id'],'prediction':pred,'correct':abs(chosen-best)<1e-6,'top_out':chosen < -1e5})
    (OUT/f'{stage}.json').write_text(json.dumps(records,indent=2))
    return {'n':len(rows),'accuracy':sum(r['correct'] for r in records)/len(rows),
            'top_out_rate':sum(r['top_out'] for r in records)/len(rows)}


def linear_probe(x,z,y,truth):
    mean=x.mean(0);std=x.std(0);std[std<1e-5]=1
    x=(x-mean)/std;z=(z-mean)/std
    center=y.mean(0)
    # Fixed ridge lambda, train-standardized features, dual solution; no dev fitting.
    coefficient=np.linalg.solve(x@x.T + 10*np.eye(len(x)),y-center)
    estimate=z@x.T@coefficient+center
    binary=estimate>=.5;actual=truth.astype(bool)
    tpr=float(binary[actual].mean());tnr=float((~binary[~actual]).mean())
    return {'cell_balanced_accuracy':(tpr+tnr)/2,'occupied_recall':tpr,'empty_recall':tnr,
            'cell_mse':float(((estimate-truth)**2).mean())}


def main():
    OUT.mkdir(exist_ok=False)
    rows={s:[json.loads(l) for l in (DATA/f'{s}.jsonl').read_text().splitlines()] for s in ('train','dev')}
    model,processor=DecisionModel.from_pretrained(model_name=os.environ.get('DECISION_ADAPTER','/content/adapter'),max_seq_length=4096,load_in_4bit=True)
    DecisionModel.for_inference(model)
    adapters=[]
    for name,module in model.named_modules():
        if hasattr(module,'lora_A') and hasattr(module,'scaling'):
            layer=int(re.search(r'language_model\.layers\.(\d+)',name)[1])
            adapters.append((layer,module,dict(module.scaling)))
    assert len(adapters)==248
    def disable(low,high):
        for layer,module,original in adapters:
            for k,v in original.items():module.scaling[k]=0.0 if low<=layer<=high else v
    def restore():disable(-1,-1)
    results={'limitations':['No separately retrained head-only baseline.',
        'Layer interventions measure effects under a co-adapted head; effects need not add.',
        'Mean-token linear probes measure decodability, not causal use or spatially optimal readout.',
        'Probe is trained on 256 existing training boards; evaluated on 64 development boards.',
        'No test evaluation or hyperparameter selection in this diagnostic.'],
        'configuration':{'probe_layers':LAYERS,'probe_train_stride':3,'ridge_lambda':10,'seed':3407,
        'features':'mean over all tokens at each language block output, including candidate text'}}
    def save():
        (OUT/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps(results),flush=True)
    results['interventions']={'full':score(model,processor,rows['dev'],'full')};save()
    try:
        for label,low,high in [('no_lora',0,31),('without_0_7',0,7),('without_8_15',8,15),('without_16_23',16,23),('without_24_31',24,31)]:
            disable(low,high)
            results['interventions'][label]=score(model,processor,rows['dev'],label);save()
    finally:restore()
    features={};hooks=[]
    def make_hook(layer):
        def hook(module,inputs,output):
            hidden=output[0] if isinstance(output,tuple) else output
            features[layer]=hidden.detach().float().mean(dim=1).squeeze(0).cpu().numpy()
        return hook
    for name,module in model.named_modules():
        match=re.search(r'language_model\.layers\.(\d+)$',name)
        if match and int(match[1]) in LAYERS:hooks.append(module.register_forward_hook(make_hook(int(match[1]))))
    assert len(hooks)==len(LAYERS)
    probe_rows={'train':rows['train'][::3],'dev':rows['dev']}
    targets={s:np.array([r['board'] for r in rs],dtype=np.float32).reshape(len(rs),-1) for s,rs in probe_rows.items()}
    prior=np.broadcast_to(targets['train'].mean(0),targets['dev'].shape)
    truth=targets['dev'].astype(bool);binary=prior>=.5
    results['cell_position_prior']={'cell_balanced_accuracy':float(.5*(binary[truth].mean()+(~binary[~truth]).mean())),
        'cell_mse':float(((prior-targets['dev'])**2).mean())}
    results['probes']={}
    try:
        for condition in ('full','no_lora'):
            restore() if condition=='full' else disable(0,31)
            collected={}
            for split,rs in probe_rows.items():
                values={layer:[] for layer in LAYERS}
                for i,row in enumerate(rs):
                    features.clear()
                    predict(model,processor,row['questions'],Image.open(DATA/row['image']).convert('RGB'))
                    assert set(features)==set(LAYERS)
                    for layer in LAYERS:values[layer].append(features[layer])
                    if (i+1)%64==0:print(f'PROBE {condition} {split} {i+1}/{len(rs)}',flush=True)
                collected[split]={layer:np.stack(v) for layer,v in values.items()}
            np.savez_compressed(OUT/f'{condition}-activations.npz',**{f'{s}_{l}':v for s,ls in collected.items() for l,v in ls.items()})
            control=targets['train'][np.random.default_rng(3407).permutation(len(targets['train']))]
            results['probes'][condition]={str(layer):{
                'real':linear_probe(collected['train'][layer],collected['dev'][layer],targets['train'],targets['dev']),
                'shuffled_label_control':linear_probe(collected['train'][layer],collected['dev'][layer],control,targets['dev'])}
                for layer in LAYERS}
            save()
    finally:
        restore()
        for hook in hooks:hook.remove()
    np.savez_compressed(OUT/'targets.npz',**targets)
    (OUT/'probe-row-ids.json').write_text(json.dumps({s:[r['id'] for r in rs] for s,rs in probe_rows.items()},indent=2))
    print('INSPECTION_OK',flush=True)


if __name__=='__main__':main()
