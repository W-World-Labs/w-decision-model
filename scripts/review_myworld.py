"""Local NVFP4 extraction and separate critique; private model-reviewed silver.

Resumable per-document sidecars retain errors, capped outputs and disagreements.
No raw source or model output reaches stdout. No cloud inference or credentials.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen

from prepare_myworld import compact, checksum, digest
from mind_myworld import TASK_RULES, PROMPT_EXAMPLES, GUIDELINE_VERSION, GUIDELINE_SHA256, QUESTIONS, FIELDS, decode_generation, generation_prompt

MODEL = 'mind-reviewer-27b-nvfp4'
EXTRACTION = TASK_RULES + '''
ANNOTATION OUTPUT CONTRACT
Return exactly one JSON object with exactly six keys: status, actor, date, place, ambiguous_fields, primary_event_evidence.
actor/date/place are JSON null or {"value":"verbatim value","evidence":"verbatim supporting quotation"}; never bare strings or the string "null".
ambiguous_fields lists genuinely unresolved alternatives from primary_event, status, actor, date, place; use [] if none. A missing field alone is not ambiguous.
If there is no uniquely supported primary event, include primary_event in ambiguous_fields, use status unknown and null field placeholders; this record will be quarantined, never learned as a negative.
primary_event_evidence is one contiguous exact quotation supporting the selected event, or an empty string when no event is supported.
Do not guess to remove ambiguity. Output only JSON, without explanations or Markdown.
FICTIONAL EXAMPLE
SOURCE:
''' + PROMPT_EXAMPLES[0]['text']+'\nJSON:\n'+compact(dict(PROMPT_EXAMPLES[0]['target'],ambiguous_fields=[],primary_event_evidence='云桥公司拟建新厂'))
ERROR_CODES = ('WRONG_EVENT','AMBIGUOUS','WRONG_ACTOR','WRONG_DATE','WRONG_PLACE','WRONG_STATUS',
               'OMITTED_FIELD','UNSUPPORTED_VALUE','INVALID_EVIDENCE','SCHEMA')
CRITIQUE = TASK_RULES + '''
CRITIC OUTPUT CONTRACT
You are auditing a proposed annotation against its source. Do not produce or rewrite an extraction.
First independently identify the primary event. Then check status, each field's role, missing explicit fields, ambiguity and every supporting quotation.
Accept only if every check passes. Reject a wrong event, a guessed/omitted field, genuine unresolved alternatives, or evidence that merely mentions a value without supporting its role.
Return exactly {"verdict":"accept","errors":[]} when all checks pass.
Otherwise return exactly {"verdict":"reject","errors":[reason codes]} using only the allowed codes below, each at most once. Give no prose, corrected values, Markdown or extra keys.
Allowed codes: '''+', '.join(ERROR_CODES)
FIELD_SCHEMA = {'anyOf':[{'type':'null'},{'type':'object','properties':{'value':{'type':'string'},
    'evidence':{'type':'string'}},'required':['value','evidence'],'additionalProperties':False}]}
ANNOTATION_SCHEMA = {'type':'object','properties':{'status':{'type':'string','enum':['happened','planned','unknown']},
    **{f:FIELD_SCHEMA for f in FIELDS},'ambiguous_fields':{'type':'array','maxItems':5,'items':{'type':'string','enum':['primary_event','status',*FIELDS]}},
    'primary_event_evidence':{'type':'string'}},'required':['status',*FIELDS,'ambiguous_fields','primary_event_evidence'],
    'additionalProperties':False}
CRITIQUE_SCHEMA = {'type':'object','properties':{'verdict':{'type':'string','enum':['accept','reject']},
    'errors':{'type':'array','maxItems':len(ERROR_CODES),'items':{'type':'string','enum':list(ERROR_CODES)}}},'required':['verdict','errors'],'additionalProperties':False}


def request(endpoint, messages, budget, schema):
    body = dict(model=MODEL, messages=messages, temperature=0, max_tokens=budget, seed=3407,
                response_format={'type':'json_schema','json_schema':{'name':'mind_review','schema':schema,'strict':True}},
                chat_template_kwargs={'enable_thinking':False})
    started = time.monotonic()
    req = Request(endpoint+'/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type':'application/json'})
    with urlopen(req, timeout=180) as response:
        result = json.load(response)
    choice = result['choices'][0]
    text = choice['message']['content']
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        parsed = None
    return dict(raw_output=text, parsed=parsed, finish_reason=choice['finish_reason'],
                usage=result.get('usage'), seconds=time.monotonic()-started, model=result.get('model'))


def annotation_fields(obj, row):
    if not isinstance(obj, dict) or set(obj) != {'status',*FIELDS,'ambiguous_fields','primary_event_evidence'}:
        raise ValueError('annotation_schema')
    if obj['ambiguous_fields'] != []:
        raise ValueError('ambiguous_annotation')
    evidence = obj['primary_event_evidence']
    if not isinstance(evidence,str) or not evidence or row['state']['text'].count(evidence)<1:
        raise ValueError('invalid_event_evidence')
    target = {k:obj[k] for k in ('status',*FIELDS)}
    decoded = decode_generation(compact(target), row)
    if decoded is None:
        raise ValueError('invalid_field_evidence')
    result = dict(target=target, spans=decoded['spans'])
    result['accepted_spans'] = {}
    for field in FIELDS:
        accepted=[]; value=target[field]
        if value is not None:
            offset=0
            while True:
                start=row['state']['text'].find(value['evidence'],offset)
                if start<0:break
                begin=start+value['evidence'].index(value['value'])
                accepted.append(dict(start=begin,end=begin+len(value['value']),quote=value['value']))
                offset=start+1
        result['accepted_spans'][field]=accepted
    return result


def freeze_dataset(output,queue,bank,bank_path,identity,identity_path,counts,targets,allow_incomplete=False):
    sidecars=output/'annotations'
    dataset = output/'dataset'; dataset.mkdir(exist_ok=False)
    split_rows = {s:[] for s in ('train','dev','calibration','test')}
    for row in queue:
        annotation_path=sidecars/(digest(row['id'])+'.json')
        if not annotation_path.is_file():
            counts[row['split']+':not_reviewed_after_target']+=1;continue
        annotation = json.loads(annotation_path.read_text())
        if not annotation['training_eligible']:
            continue
        if targets and len(split_rows[row['split']])>=targets[row['split']]:
            counts[row['split']+':accepted_not_selected_due_target']+=1;continue
        row.update(target=annotation['target'], spans=annotation['spans'], accepted_spans=annotation['accepted_spans'], questions=QUESTIONS,
            gold={'status':annotation['target']['status']}, label_origin=identity.get('label_origin','27B NVFP4 extraction + same-model stateless critique; silver'),
            annotation_id=annotation['annotation_id'], training_eligible=True,
            source_label_tier=row['label_tier'],label_tier='model-reviewed-silver',review_status='reviewed')
        split_rows[row['split']].append(row)
    for split, rows in split_rows.items():
        (dataset/(split+'.jsonl')).write_text(''.join(compact(r)+'\n' for r in rows))
    trainable=len(split_rows['train'])>=64 and all(len(split_rows[s])>=16 for s in ('dev','calibration','test'))
    assert trainable or allow_incomplete,'insufficient_reviewed_pilot_coverage'
    if targets:assert {s:len(rows) for s,rows in split_rows.items()}==targets,'accepted_target_not_reached'
    final = dict(protocol_id='mind-myworld-primary-event-v1', guideline_version=GUIDELINE_VERSION,guideline_sha256=GUIDELINE_SHA256,
        counts={s:len(v) for s,v in split_rows.items()},
        candidate_pool_counts=bank['review_queue_counts'],accepted_targets=targets,
        reviewed_queue_counts={s:counts[s+':reviewed'] for s in split_rows},review_counts=dict(counts),fields=FIELDS,
        label_tier=identity['label_tier'], source_use=bank['source_use'], privacy='private',
        review_identity_sha256=checksum(identity_path), source_bank_manifest_sha256=checksum(bank_path/'manifest.json'),
        max_seq_length=4096, generation_max_new_tokens=384, evaluation_batch=2,
        limitations=bank['limitations']+[identity.get('label_limitation','Same-model extraction/critique silver; NOT independently adjudicated human gold.'),
            'Only structurally valid, unambiguous and critic-accepted documents admitted; report selection coverage.',
            'Gold is a trainer API key for the status target, not a claim of human annotation.'],
        sha256={s:checksum(dataset/(s+'.jsonl')) for s in split_rows})
    if not trainable:final.update(protocol_id='mind-myworld-primary-event-review-only-v1',trainable=False)
    (dataset/'data-manifest.json').write_text(compact(final)+'\n')
    print('MODEL_REVIEW_COMPLETE',compact(dict(counts=final['counts'],review_counts=counts)),flush=True)
    return final


def main(args):
    os.umask(0o077); args.output.mkdir(parents=True, exist_ok=True)
    sidecars = args.output/'annotations'; sidecars.mkdir(exist_ok=True)
    bank = json.loads((args.bank/'manifest.json').read_text())
    assert bank['files']['review-queue.jsonl']['sha256'] == checksum(args.bank/'review-queue.jsonl')
    queue = [json.loads(x) for x in (args.bank/'review-queue.jsonl').read_text().splitlines()]
    targets=bank.get('accepted_targets')
    student_limits=dict(max_seq_length=4096,generation_max_new_tokens=384,label_tier='model-reviewed-silver')
    tok=None;student_identity=None
    if args.base:
        from transformers import AutoTokenizer
        from mind_models import tokenizer_directory
        from prepare_mind_myworld import admit_row
        tok=AutoTokenizer.from_pretrained(tokenizer_directory(args.base),local_files_only=True,trust_remote_code=False)
        student_identity=dict(base=args.base,tokenizer_sha256=checksum(tokenizer_directory(args.base)/'tokenizer.json'),limits=student_limits)
    if targets:
        assert tok is not None,'Accepted quotas require exact student-tokenizer admission.'
        assert set(targets)=={'train','dev','calibration','test'} and targets['train']>=64 and all(type(n) is int and n>=16 for n in targets.values())
    identity = dict(protocol_id='mind-myworld-model-review-v2', source_bank_manifest_sha256=checksum(args.bank/'manifest.json'),
        queue_sha256=checksum(args.bank/'review-queue.jsonl'), teacher=MODEL, endpoint=args.endpoint,
        guideline_version=GUIDELINE_VERSION, guideline_sha256=GUIDELINE_SHA256,
        extraction_prompt_sha256=digest(EXTRACTION), critique_prompt_sha256=digest(CRITIQUE),
        code_sha256={p:checksum(Path(__file__).with_name(p)) for p in ('review_myworld.py','mind_models.py','mind_myworld.py','mind_data.py','prepare_mind_myworld.py','prepare_myworld.py')},
        accepted_targets=targets,student_admission=student_identity,
        label_tier='model-reviewed-silver', human_review=False,
        independence='Separate stateless extraction/critique prompts, SAME 27B weights; correlated errors remain.',
        source_use=bank['source_use'], privacy='private', max_tokens=dict(extraction=640,critique=192),
        created_at=datetime.now(timezone.utc).isoformat())
    path = args.output/'review-identity.json'
    if path.exists():
        previous = json.loads(path.read_text())
        assert {k:v for k,v in previous.items() if k!='created_at'} == {k:v for k,v in identity.items() if k!='created_at'}
    else:
        path.write_text(compact(identity)+'\n')
    implementation = args.output/'implementation'; implementation.mkdir(exist_ok=True)
    for name, expected in identity['code_sha256'].items():
        copy = implementation/name
        if not copy.exists():shutil.copyfile(Path(__file__).with_name(name),copy)
        assert checksum(copy)==expected
    deadline = time.monotonic()+args.max_minutes*60

    def review(row):
        path = sidecars/(digest(row['id'])+'.json')
        if path.exists():
            old = json.loads(path.read_text()); assert old['input_sha256'] == row['input_sha256']
            return old
        result = dict(annotation_id=digest(row['id']+identity['extraction_prompt_sha256']), observation_id=row['id'],
            observation_sha256=row['observation_sha256'], input_sha256=row['input_sha256'], locator=row['locator'],
            split=row['split'], group_id=row['group_id'], task_id=row['task_id'], task_schema_version=1,
            guideline_version=identity['guideline_version'], label_tier='model-reviewed-silver',
            review_status='unreviewed', training_eligible=False,
            annotation_coverage=dict(input='source.title + source.excerpt',fields=list(FIELDS)+['status'],
                                     exhaustive=False,scope='one primary event; not exhaustive entities/events'))
        if time.monotonic()>deadline:
            raise TimeoutError('review_wall_limit')
        try:
            if tok is not None and len(tok(generation_prompt(row,tok),add_special_tokens=False)['input_ids'])>=student_limits['max_seq_length']:
                result['student_admission']=dict(compatible=False,reason='unsupported_context_length')
                raise ValueError('student_unsupported_context_length')
            result['extraction'] = request(args.endpoint, [{'role':'system','content':EXTRACTION},
                {'role':'user','content':row['state']['text']}], 640, ANNOTATION_SCHEMA)
            extraction = result['extraction']; obj = extraction['parsed']
            if extraction['finish_reason'] != 'stop':
                raise ValueError('extraction_token_limit')
            result.update(annotation_fields(obj,row));target=result['target']
            result['critique'] = request(args.endpoint,[{'role':'system','content':CRITIQUE},
                {'role':'user','content':compact(dict(source_text=row['state']['text'],proposed_annotation=obj))}],192, CRITIQUE_SCHEMA)
            critique = result['critique']
            if critique['finish_reason'] != 'stop':
                raise ValueError('critique_token_limit')
            verdict = critique['parsed']
            if not isinstance(verdict,dict) or set(verdict) != {'verdict','errors'} or verdict['verdict']!='accept' or verdict['errors']!=[]:
                raise ValueError('critic_rejected')
            if tok is not None:
                candidate=dict(row,target=target,spans=result['spans'],accepted_spans=result['accepted_spans'])
                student,reason=admit_row(candidate,tok,student_limits)
                result['student_admission']=dict(compatible=reason is None,reason=reason)
                if reason:raise ValueError('student_'+reason)
                result['spans']=student['spans']
            result.update(review_status='reviewed', training_eligible=True)
        except Exception as exc:
            result['reason'] = str(exc) if isinstance(exc,ValueError) and str(exc) in (
                'extraction_token_limit','annotation_schema','ambiguous_annotation','invalid_event_evidence',
                'invalid_field_evidence','critique_token_limit','critic_rejected',
                'student_target_exceeds_generation_budget','student_unsupported_context_length',
                'student_unsupported_token_boundary','student_unsupported_source_boundary') else type(exc).__name__
        temporary = path.with_suffix('.partial')
        temporary.write_text(compact(result)+'\n'); temporary.rename(path)
        return result

    counts = Counter()
    def record(result):
        counts[result['split']+':reviewed']+=1
        counts[result['split']+':accepted']+=result['training_eligible'];counts[result.get('reason','accepted')]+=1
        counts['extraction_responses']+='extraction' in result;counts['critique_responses']+='critique' in result
        if sum(v for k,v in counts.items() if k.endswith(':reviewed'))%16==0:
            (args.output/'progress.json').write_text(compact(dict(counts=counts))+'\n')
            print('MODEL_REVIEW_PROGRESS',compact(counts),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        if targets:
            for split in ('train','dev','calibration','test'):
                target=targets[split]
                part=[row for row in queue if row['split']==split]
                for begin in range(0,len(part),2):
                    if counts[split+':accepted']>=target:break
                    # Complete each fixed-order pair before admitting the next;
                    # model latency must not choose which documents are retained.
                    for result in pool.map(review,part[begin:begin+2]):record(result)
        else:
            for future in as_completed([pool.submit(review,row) for row in queue]):record(future.result())
    freeze_dataset(args.output,queue,bank,args.bank,identity,path,counts,targets)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--endpoint',default='http://127.0.0.1:18196'); p.add_argument('--max-minutes',type=float,default=165)
    p.add_argument('--base',help='Student original checkpoint; accepted quotas count only token-compatible examples.')
    main(p.parse_args())
