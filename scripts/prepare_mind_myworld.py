"""Freeze tokenizer-compatible pilot admission with explicit excluded counts.

Never truncates text or changes a label. Unsupported lengths/token boundaries
are retained in an exclusion sidecar and the parent coverage denominator.
"""
import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
from mind_models import tokenizer_directory
from transformers import AutoTokenizer
from mind_myworld import FIELDS, compact, sha, load, generation_prompt, GUIDELINE_VERSION, GUIDELINE_SHA256


def admit_row(original, tok, manifest):
    """Apply the same lossless student admission during review and preparation."""
    row=deepcopy(original)
    row['source_label_tier']=row.get('source_label_tier',row['label_tier'])
    row['label_tier']=manifest['label_tier'];row['review_status']='reviewed'
    text=row['state']['text'];enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
    target_len=len(tok(compact(row['target'])+tok.eos_token,add_special_tokens=False)['input_ids'])
    total_len=len(tok(generation_prompt(row,tok),add_special_tokens=False)['input_ids'])+target_len
    if target_len>manifest['generation_max_new_tokens']:return row,'target_exceeds_generation_budget'
    if len(enc['input_ids'])>manifest['max_seq_length'] or total_len>manifest['max_seq_length']:
        return row,'unsupported_context_length'
    for field in FIELDS:
        if row['spans'][field] is None:continue
        compatible=[]
        for span in row['accepted_spans'][field]:
            first=[j for j,(a,z) in enumerate(enc['offset_mapping']) if a<=span['start']<z]
            last=[j for j,(a,z) in enumerate(enc['offset_mapping']) if a<span['end']<=z]
            if first and last and text[enc['offset_mapping'][first[0]][0]:enc['offset_mapping'][last[-1]][1]].strip()==span['quote']:
                compatible.append(span)
        if not compatible:return row,'unsupported_token_boundary'
        row['spans'][field]=compatible[0]
    row['evidence']=[];title_length=len(row['source']['title'])
    for field in FIELDS:
        for span in row['accepted_spans'][field]:
            if span['end']<=title_length:source_field,offset='title',0
            elif span['start']>=title_length+2:source_field,offset='excerpt',title_length+2
            else:return row,'unsupported_source_boundary'
            a,z=span['start']-offset,span['end']-offset
            assert row['source'][source_field][a:z]==span['quote']
            row['evidence'].append(dict(field=field,text_pointer='/source/'+source_field,start=a,end=z,
                quote=span['quote'],role='source',source_id=row['source_id'],source_revision=row['source_revision']))
    return row,None


def main(args):
    os.umask(0o077)
    manifest=json.loads((args.reviewed/'data-manifest.json').read_text())
    assert manifest['protocol_id']=='mind-myworld-primary-event-v1'
    assert (manifest.get('guideline_version'),manifest.get('guideline_sha256'))==(GUIDELINE_VERSION,GUIDELINE_SHA256), 'Use the matching frozen prompt code for legacy labels, or review a new dataset with the current guideline.'
    args.output.mkdir(parents=True,exist_ok=False)
    tok=AutoTokenizer.from_pretrained(tokenizer_directory(args.base),local_files_only=True,trust_remote_code=False)
    counts=Counter();split_counts={};files={}
    with (args.output/'excluded.jsonl').open('x') as exclusions:
        for split in ('train','dev','calibration','test'):
            path=args.reviewed/(split+'.jsonl');assert sha(path)==manifest['sha256'][split]
            admitted=[]
            for original in load(path):
                row,reason=admit_row(original,tok,manifest)
                counts[split+':reviewed_accepted']+=1
                if reason:
                    counts[split+':'+reason]+=1
                    exclusions.write(compact(dict(id=row['id'],split=split,input_sha256=row['input_sha256'],reason=reason))+'\n')
                else:
                    admitted.append(row)
            split_counts[split]=len(admitted)
            path=args.output/(split+'.jsonl');path.write_text(''.join(compact(r)+'\n' for r in admitted));files[split]=sha(path)
    assert split_counts['train']>=64 and all(split_counts[s]>=16 for s in ('dev','calibration','test')), 'insufficient_student_compatible_coverage'
    manifest.update(counts=split_counts,sha256=files,parent_reviewed_manifest_sha256=sha(args.reviewed/'data-manifest.json'),
        student_admission=dict(counts=dict(counts),base=str(args.base),tokenizer_sha256=sha(tokenizer_directory(args.base)/'tokenizer.json'),
                               implementation_sha256=sha(Path(__file__)),excluded_sha256=sha(args.output/'excluded.jsonl')))
    manifest['limitations']+=['Tokenizer/context admission exclusions reported separately; metrics apply to this compatible subset, not all input documents.']
    (args.output/'data-manifest.json').write_text(compact(manifest)+'\n')
    print('STUDENT_DATA_FROZEN',compact(dict(counts=split_counts,admission=counts)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reviewed',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--base',required=True)
    main(p.parse_args())
