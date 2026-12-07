"""Research-only train targets and separate dev diagnostics from pinned StartLux inference.

Runs in an isolated transformers 5.8 environment, not the student training env.
Keeps the teacher's official bidirectional attention and wide-choice pipeline.
"""
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import time
from startlux_decide.modelcfg import load_model_folder,load_tokenizer
from startlux_decide.backends.transformers import TransformersBackend
from startlux_decide.pipeline import Decider

ROOT=Path('/content/text-data');OUT=Path('/content/teacher-distillation')


def parsed(x):return json.loads(x) if isinstance(x,str) else x


def target(question,gold):
    kind=question['type']
    keys=['false','true'] if kind=='noul' else [str(i) for i in range(len(question['criteria']))] if kind=='score' else list(question['criteria'])
    g=gold if isinstance(gold,dict) else {'label':gold}
    label=str(g.get('label','')).lower() if kind=='noul' else str(g.get('label',''))
    probs=g.get('probabilities')
    if probs is None and kind=='noul' and 'noul' in g:probs={'true':g['noul'],'false':1-g['noul']}
    p={str(k):float(probs.get(str(k),0)) if probs is not None else float(str(k)==label) for k in keys}
    assert all(v>=0 for v in p.values()) and sum(p.values())>0
    total=sum(p.values());return {k:v/total for k,v in p.items()}


async def main():
    OUT.mkdir(exist_ok=False)
    folder=load_model_folder('/content/teacher-model');tok=load_tokenizer(folder.path)
    assert folder.bidirectional
    backend=TransformersBackend(folder.path,tok,folder.bidirectional,device='cuda')
    await backend.start()
    assert backend.check, 'Bidirectional verification missing'
    decider=Decider(folder,backend,context_length=16384)
    meta={'model':'startlux-models/StartLux-Decision-v1.1-27B-Instant','revision':'32e7d35d74db615c4a059181efbf21c5421f3561',
          'engine_commit':'83fe6c7d61a687a6e17f118b4f7d8f429f5d3a01','engine':backend.describe(),
          'license':'CC-BY-NC-4.0; private non-commercial research','teacher_mix':.7,
          'gate':'use .7 teacher + .3 existing gold only when teacher agrees with gold argmax, confidence >= .5 and none_probability < .2; otherwise retain gold',
          'wide_choices':'official grouped approximation for >25 candidates, not full joint softmax',
          'dev_rows_per_task':16,'train_rows_per_task':128}
    (OUT/'manifest.json').write_text(json.dumps(meta,indent=2));stats=defaultdict(lambda:{'decisions':0,'correct':0,'mixed':0});started=time.monotonic()
    try:
        for split,limit in [('dev',16),('train',128)]:
            counts=defaultdict(int)
            with (OUT/f'{split}-targets.jsonl').open('w') as output:
                for line in (ROOT/f'{split}.jsonl').read_text().splitlines():
                    row=json.loads(line);task=row['task']
                    if counts[task]>=limit:continue
                    counts[task]+=1;q=parsed(row['questions']);gold=parsed(row['gold'])
                    decision=await asyncio.wait_for(decider.decide(row['state'],q),timeout=180)
                    distilled={};audit={}
                    for name,question in q.items():
                        original=target(question,gold[name]);answer=decision.answers[name]
                        raw=answer.get('probabilities')
                        if question['type']=='noul':raw={'true':answer['noul'],'false':1-answer['noul']}
                        assert raw is not None and set(raw)==set(original),(name,raw,original)
                        total=sum(raw.values());probs={k:float(raw[k])/total for k in original}
                        choice=max(probs,key=probs.get);correct=original[choice]>=max(original.values())-1e-6
                        keep=correct and max(probs.values())>=.5 and answer.get('none_probability',0)<.2
                        blended={k:.7*probs[k]+.3*v for k,v in original.items()} if keep else original
                        distilled[name]={'probabilities':blended};audit[name]={'teacher':answer,'mixed':keep,'correct':correct}
                        st=stats[f'{split}:{task}'];st['decisions']+=1;st['correct']+=int(correct);st['mixed']+=int(keep)
                    output.write(json.dumps({**row,'questions':q,'gold':distilled,'original_gold':gold,'teacher_audit':audit})+'\n');output.flush()
                    if sum(counts.values())%16==0:
                        print(split,sum(counts.values()),f'{time.monotonic()-started:.1f}s',flush=True)
                        (OUT/'stats.json').write_text(json.dumps(dict(stats),indent=2))
            assert len(counts)==6 and all(n==limit for n in counts.values()),counts
        (OUT/'stats.json').write_text(json.dumps(dict(stats),indent=2));print('DISTILL_OK',flush=True)
    finally:await backend.close()


if __name__=='__main__':asyncio.run(main())
