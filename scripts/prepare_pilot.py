"""Prepare disjoint, deterministic small-model training and benchmark diagnostics."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import urllib.request
from datasets import load_dataset
from huggingface_hub import HfApi


def key(text):
    return hashlib.sha256(' '.join(str(text).lower().split()).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kit', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.kit.resolve()))
    from decision_index.suite.build.layout import choice_row
    from decision_index.suite.build.acquire import HTTP
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = {}

    def http(name):
        url, expected = HTTP[name]
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        assert hashlib.sha256(data).hexdigest() == expected, name
        provenance[name] = {'url': url, 'sha256': expected}
        return data.decode()

    def hf(repo, config, revision):
        info = HfApi().dataset_info(repo, revision=revision)
        provenance[repo] = {'revision': info.sha, 'license': (info.card_data or {}).get('license')}
        return load_dataset(repo, config, revision=info.sha)

    def row(task, split, ident, text, options, answer, group=None):
        r = choice_row(task, split, ident, text, options, answer)
        r['group_key'] = key(group if group is not None else text)
        return r

    pools = {}
    labels = json.loads(http('raw/banking77/categories.json'))
    test = list(csv.DictReader(io.StringIO(http('raw/banking77/test.csv'))))
    url = 'https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv'
    with urllib.request.urlopen(url, timeout=60) as response: data = response.read()
    assert hashlib.sha256(data).hexdigest() == 'b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b'
    provenance['banking77_train'] = {'url': url, 'sha256': hashlib.sha256(data).hexdigest(), 'license': 'CC-BY-4.0 (dataset card)'}
    train = list(csv.DictReader(io.StringIO(data.decode())))
    pools['banking77'] = {s: [row('BANKING77', s, i, 'Classify the banking intent of this user request:\n'+r['text'], labels, labels.index(r['category']), r['text']) for i,r in enumerate(rs)] for s,rs in [('train',train),('test',test)]}
    raw = json.loads(http('raw/clinc150/data_full.json'))
    labels = sorted({x[1] for x in raw['train']} | {'oos'})
    descriptions = ['out of scope: none of the listed intents' if x=='oos' else x.replace('_',' ') for x in labels]
    pools['clinc150'] = {s: [row('CLINC150+OOS', s, i, 'Classify the intent of this user request, or choose out of scope if none applies:\n'+t, descriptions, labels.index(l), t) for i,(t,l) in enumerate(raw[s]+raw['oos_'+s])] for s in ['train','test']}
    raw = hf('Rowan/hellaswag', None, '218ec52e09a7e7462a5400043bb9a69a41d06b76')
    clean = lambda s: ' '.join(str(s).split())
    pools['hellaswag'] = {s: [row('HellaSwag', sp, i, 'Which continuation is most plausible?\n'+clean(r['ctx']), [clean(x) for x in r['endings']], int(r['label']), r.get('source_id',r['ctx'])) for i,r in enumerate(raw[sp])] for s,sp in [('train','train'),('test','validation')]}
    raw = hf('allenai/winogrande', 'winogrande_xl', '01e74176c63542e6b0bcb004dcdea22d94fb67b5')
    pools['winogrande'] = {s: [row('WinoGrande', sp, i, 'Which option correctly fills the blank?\n'+r['sentence'], [r['option1'],r['option2']], int(r['answer'])-1,r['sentence']) for i,r in enumerate(raw[sp])] for s,sp in [('train','train'),('test','validation')]}
    raw = hf('facebook/anli', None, '8e4813d81f46d313dac7892e1c28076917cfcdf9')
    pools['anli'] = {s: [row('ANLI', sp, r['uid'], 'Classify the relationship between the premise and hypothesis.\nPremise: '+r['premise']+'\nHypothesis: '+r['hypothesis'], ['entailment','neutral','contradiction'], int(r['label']),r['premise']) for sp in [s+'_r1',s+'_r2',s+'_r3'] for r in raw[sp]] for s in ['train','test']}
    raw = hf('LocalLLaMA/typed-decisions','all','e742f0a6998cf98bae8086d1dfc139bc601b284a')
    pools['typed'] = {s: [dict(r, id=f'typed:{s}:{i}', group_key=key(r['state'])) for i,r in enumerate(raw[s])] for s in ['train','test']}
    # Exclude groups from ALL original evaluation rows, not only our test sample.
    eval_keys = {r['group_key'] for pool in pools.values() for r in pool['test']}
    parts = {s: [] for s in ['train','dev','calibration','test']}
    counts = {}
    for task, pool in pools.items():
        candidates = {s: [] for s in parts}
        seen = set()
        for r in sorted(pool['train'],key=lambda r:key(r['id'])):
            g = r['group_key']
            if g in eval_keys or g in seen: continue
            seen.add(g)
            bucket = int(g[:8],16)%10
            split = 'dev' if bucket==0 else 'calibration' if bucket==1 else 'train'
            candidates[split].append(r)
        candidates['test'] = sorted(pool['test'],key=lambda r:key(r['id']))
        counts[task] = {}
        for split, limit in [('train',512),('dev',48),('calibration',48),('test',128)]:
            chosen = candidates[split][:limit]
            assert len(chosen)==limit, (task,split,len(chosen))
            counts[task][split] = len(chosen)
            parts[split].extend(dict(r, task=task) for r in chosen)
    for a in parts:
        for b in parts:
            if a!=b: assert not ({r['group_key'] for r in parts[a]} & {r['group_key'] for r in parts[b]}), (a,b)
    random.Random(3407).shuffle(parts['train'])
    hashes={}
    for split, rows in parts.items():
        path=args.output/f'{split}.jsonl'
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        hashes[split]=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest={'seed':3407,'counts':counts,'sources':provenance,'sha256':hashes,'scope':'fixed 128-row diagnostics per source, NOT full DI; five DI task formats plus typed-decisions', 'split_policy':'entire normalized source groups; exclude all original eval groups from train/dev/calibration; exact normalized group hash, not semantic decontamination', 'kit_revision':'f5a6e4fd85fed05e77878dfc4966d0568bfb45ec'}
    (args.output/'data-manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(counts),flush=True)


if __name__=='__main__':main()
