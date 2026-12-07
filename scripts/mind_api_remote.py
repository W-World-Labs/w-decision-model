"""Private CPU-only storage/validation worker; JSON lines over owned-host SSH."""
from collections import Counter
from copy import deepcopy
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

from prepare_myworld import compact, checksum, digest
from review_myworld import annotation_fields, freeze_dataset
from mind_myworld import GUIDELINE_VERSION, GUIDELINE_SHA256
from mind_models import tokenizer_directory

ROOT=Path('/private/decision-data/mind-api-console')
SPLITS=('train','dev','calibration','test')


def atomic(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial');temp.write_text(compact(value)+'\n');temp.replace(path)


class Worker:
    def __init__(self):
        self.rows={};self.config=None;self.tokenizer=None;self.cache_bytes=None

    def init(self,config):
        assert re.fullmatch('[a-f0-9]{32}',config['id'])
        self.config=config;self.output=ROOT/'jobs'/config['id'];self.output.mkdir(parents=True,exist_ok=True)
        if config.get('demo'):
            texts=['Cloudbridge plans a factory.\n\nCloudbridge plans a factory; no site or date has been announced.',
                   'SampleCo opened a factory yesterday in Ningbo.\n\nSampleCo opened a factory yesterday in Ningbo.']
            queue=[dict(id=digest(t),group_id=digest(t),split='train',state=dict(text=t),input_sha256=digest(t),source=dict(title=t.split('\n')[0],excerpt=t.split('\n\n')[1])) for t in texts]
            self.bank=dict(review_queue_counts=dict(train=2,dev=0,calibration=0,test=0),limitations=['Fictional engineering check only; not Mind training data.'],privacy='private')
        else:
            self.bank_path=Path(config['bank']).resolve()
            assert str(self.bank_path).startswith('/private/decision-data/') and not self.bank_path.is_symlink()
            self.bank=json.loads((self.bank_path/'manifest.json').read_text());assert self.bank['privacy']=='private'
            expected=('mind-paper-source-bank-v1' if config['task']['id'].endswith('-paper') else 'mind-fineweb-source-bank-v1') if config['task']['kind']=='mind-graph' else 'mind-myworld-source-bank-v1'
            assert self.bank['protocol_id']==expected
            p=self.bank_path/'review-queue.jsonl';assert checksum(p)==self.bank['files']['review-queue.jsonl']['sha256']
            queue=[json.loads(line) for line in p.read_text().splitlines()]
        self.queue=queue;self.rows={row['id']:row for row in queue}
        assert len(self.rows)==len(queue)
        content_splits={};group_splits={}
        for row in queue:
            assert group_splits.setdefault(row['group_id'],row['split'])==row['split'],'group_crosses_splits'
            assert row['split'] in SPLITS and digest(row['state']['text'])==row['input_sha256']
            old=content_splits.setdefault(row['input_sha256'],row['split']);assert old==row['split'],'content_crosses_splits'
        for s in SPLITS:assert config['targets'][s]<=sum(r['split']==s for r in queue)
        inputs=self.output/'input';inputs.mkdir(exist_ok=True)
        if config.get('demo'):
            if not (inputs/'manifest.json').exists():
                atomic(inputs/'manifest.json',self.bank)
                (inputs/'review-queue.jsonl').write_text(''.join(compact(r)+'\n' for r in queue))
        else:
            for name in ('manifest.json','review-queue.jsonl','split-registry.json'):
                source=self.bank_path/name
                if not source.exists():continue
                dest=inputs/name
                if dest.exists():assert checksum(dest)==checksum(source)
                else:shutil.copyfile(source,dest)
        immutable={k:v for k,v in config.items() if k not in ('budget_usd','workers','max_workers','auto_concurrency','cache_days','cache_mib','max_calls','backup_every')}
        implementation={p.name:checksum(p) for p in Path(__file__).parent.iterdir() if p.suffix=='.py' or p.name=='paper-framework.json'}
        tokenizer_files={}
        if config['task']['kind'] in ('mind-primary-event','mind-graph'):
            for name in ('tokenizer.json','tokenizer_config.json','chat_template.jinja','config.json','special_tokens_map.json','added_tokens.json','vocab.json','merges.txt'):
                p=(Path(config['base']) if name=='config.json' else tokenizer_directory(config['base']))/name
                if p.is_file():tokenizer_files[str(p.relative_to(config['base']))]=checksum(p)
        version,guideline_sha=GUIDELINE_VERSION,GUIDELINE_SHA256
        if config['task']['kind']=='mind-graph':
            from mind_graph import GUIDELINE_VERSION as version,GUIDELINE_SHA256 as guideline_sha
        identity=dict(config=immutable,implementation_sha256=implementation,student_tokenizer_sha256=tokenizer_files,guideline_version=version,guideline_sha256=guideline_sha,label_tier='model-reviewed-silver',
            label_origin=config['model']+' source-only extraction + same-model stateless critique; silver',
            label_limitation='Hosted same-model extraction/critique silver; not independent human gold.',source_bank=self.bank,
            credential_policy='API/Drive credentials remain on workstation; business text never persisted there.')
        p=self.output/'review-identity.json'
        if p.exists():assert json.loads(p.read_text())==identity,'immutable_job_identity_changed'
        else:atomic(p,identity)
        for name in implementation:
            dest=self.output/'implementation'/name;dest.parent.mkdir(exist_ok=True)
            if dest.exists():assert checksum(dest)==implementation[name]
            else:shutil.copyfile(Path(__file__).with_name(name),dest)
        self.identity=identity
        if config['task']['kind'] in ('mind-primary-event','mind-graph'):
            from transformers import AutoTokenizer
            self.tokenizer=AutoTokenizer.from_pretrained(tokenizer_directory(config['base']),local_files_only=True,trust_remote_code=False)
        return self.status()

    def status(self):
        counts=Counter();accepted={s:0 for s in SPLITS};reviewed={s:0 for s in SPLITS}
        for p in (self.output/'annotations').glob('*.json'):
            r=json.loads(p.read_text());expected=r.get('record_sha256')
            assert expected==digest(compact({k:v for k,v in r.items() if k!='record_sha256'})),'annotation_integrity_failed'
            assert r['id'] in self.rows and r['input_sha256']==self.rows[r['id']]['input_sha256'],'annotation_context_mismatch'
            s=r['split'];reviewed[s]+=1;counts[r.get('reason','accepted')]+=1
            accepted[s]+=bool(r['training_eligible'])
        return dict(accepted=accepted,reviewed=reviewed,reasons=dict(counts),candidate_counts=self.bank['review_queue_counts'],output=str(self.output))

    def next(self,split,limit):
        from mind_paper import module_contract
        def content(r):
            if r.get('task_scope','').startswith('paper:'):return dict(source=r['state']['text'],MODULE_CONTRACT=module_contract(r['task_scope']),observed_scope=r['source']['observed_scope'])
            return r['state']['text']
        return [dict(id=r['id'],content=content(r),input_sha256=r['input_sha256']) for r in self.queue
                if r['split']==split and not (self.output/'annotations'/(digest(r['id'])+'.json')).exists()][:limit]

    def quality(self,job_id=None):
        # Read-only derived report. Never return source text, model output or IDs.
        if job_id is not None:assert re.fullmatch('[a-f0-9]{32}',job_id)
        output=ROOT/'jobs'/job_id if job_id else self.output
        identity=json.loads((output/'review-identity.json').read_text())
        rows={r['id']:r for r in map(json.loads,(output/'input'/'review-queue.jsonl').read_text().splitlines())}
        reasons=Counter();ambiguity=Counter();critic=Counter();evidence=Counter();boundary=Counter();graph_errors=Counter();repair_counts=Counter();examples=[];samples=[];seen=set();tokenizer=None
        for p in sorted((output/'annotations').glob('*.json'),key=lambda p:p.stat().st_mtime):
            record=json.loads(p.read_text())
            assert record['record_sha256']==digest(compact({k:v for k,v in record.items() if k!='record_sha256'}))
            row=rows[record['id']];assert row['input_sha256']==record['input_sha256']
            reason=record.get('reason','accepted');reasons[reason]+=1
            obj=(record.get('extraction') or {}).get('parsed') or {}
            if identity['config']['task']['kind']=='mind-graph':
                from mind_graph import decode_generation,compile_indexed_annotation
                try:
                    target=compile_indexed_annotation(row,obj) if identity['config']['task']['version'].endswith('.index1') else obj
                    graph_errors.update(decode_generation(compact(target),row)['validation']['errors'])
                except ValueError as error:graph_errors[error.args[0]]+=1
                repaired=bool((record.get('extraction') or {}).get('initial_extraction'))
                repair_counts['attempted']+=repaired;repair_counts['accepted_after_repair']+=repaired and record['training_eligible']
            if reason=='ambiguous_annotation':ambiguity.update(set(obj.get('ambiguous_fields',[])))
            if reason=='critic_rejected':critic.update(set(((record.get('critique') or {}).get('parsed') or {}).get('errors',[])))
            if reason in ('invalid_field_evidence','invalid_event_evidence'):
                if reason=='invalid_event_evidence':
                    quote=obj.get('primary_event_evidence');evidence['primary_event:empty' if not quote else 'primary_event:not_literal_source']+=1
                else:
                    for field in ('actor','date','place'):
                        value=obj.get(field)
                        if value is None:continue
                        quote=value.get('evidence');text=value.get('value')
                        subtype='empty' if not quote or not text else 'not_literal_source' if quote not in row['state']['text'] else 'value_not_unique_in_evidence' if quote.count(text)!=1 else None
                        if subtype:evidence[field+':'+subtype]+=1
            if reason=='student_unsupported_token_boundary' and identity['config']['task']['kind']=='mind-graph':boundary['graph_auxiliary_span']+=1
            if reason=='student_unsupported_token_boundary' and identity['config']['task']['kind']=='mind-primary-event':
                if tokenizer is None:
                    from transformers import AutoTokenizer
                    tokenizer=self.tokenizer or AutoTokenizer.from_pretrained(tokenizer_directory(identity['config']['base']),local_files_only=True,trust_remote_code=False)
                fields=annotation_fields(obj,row);text=row['state']['text'];offsets=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
                for field,spans in fields['accepted_spans'].items():
                    if not spans:continue
                    compatible=False;extra=[]
                    for span in spans:
                        first=[a for a,z in offsets if a<=span['start']<z];last=[z for a,z in offsets if a<span['end']<=z]
                        if first and last:
                            compatible|=text[first[0]:last[-1]].strip()==span['quote']
                            extra.append(dict(field=field,value_chars=len(span['quote']),leading_chars=span['start']-first[0],trailing_chars=last[-1]-span['end']))
                    if not compatible:
                        boundary[field]+=1
                        if len(examples)<8 and extra:examples.append(extra[0])
            for kind in ('extraction','critique'):
                result=record.get(kind) or {};key=result.get('request_key')
                if not key or key in seen or 'seconds' not in result:continue
                seen.add(key);usage=result.get('usage') or {}
                samples.append(dict(seconds=result['seconds'],output_tokens=usage.get('completion_tokens'),stream=result.get('stream',False),
                    ttft_seconds=result.get('ttft_seconds'),content_span_seconds=result.get('content_span_seconds'),
                    reasoning_tokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens') or result.get('reasoning_chars',0)))
        return dict(asof=time.time(),reviewed=sum(reasons.values()),reasons=dict(reasons),ambiguous_fields=dict(ambiguity),critic_codes=dict(critic),
            evidence_checks=dict(evidence),boundary_fields=dict(boundary),boundary_examples=examples,graph_errors=dict(graph_errors),repair_counts=dict(repair_counts),request_samples=samples[-128:],
            semantics='Counts are automatic rule triggers or same-model review disagreements, not human adjudication. Field/code totals can exceed record totals.')

    def validate(self,id,annotation):
        if self.config['task']['kind']=='mind-graph':
            from mind_graph import admit_annotation,compile_indexed_annotation
            try:
                if self.config['task']['version'].endswith('.index1'):annotation=compile_indexed_annotation(self.rows[id],annotation)
                row=self.rows[id]
                if '.general1.' in self.config['task']['version']:row=dict(row,task_scope='named_general_kg_v1')
                _,reason=admit_annotation(row,annotation,self.tokenizer)
                return dict(reason=reason)
            except ValueError as error:return dict(reason=error.args[0],details=error.args[1] if len(error.args)>1 else None)
        if self.config['task']['kind']!='mind-primary-event':return dict(reason=None)
        row=self.rows[id]
        try:
            fields=annotation_fields(annotation,row)
            from prepare_mind_myworld import admit_row
            _,reason=admit_row(dict(row,**fields),self.tokenizer,dict(max_seq_length=4096,generation_max_new_tokens=384,label_tier='model-reviewed-silver'))
            return dict(reason='student_'+reason if reason else None)
        except ValueError as e:return dict(reason=str(e))

    def commit(self,id,extraction,critique,reason=None):
        row=self.rows[id];p=self.output/'annotations'/(digest(id)+'.json')
        value=dict(annotation_id=digest(id+checksum(self.output/'review-identity.json')),id=id,group_id=row['group_id'],input_sha256=row['input_sha256'],split=row['split'],
            extraction=extraction,critique=critique,training_eligible=False,review_status='unreviewed')
        reason=reason or self.validate(id,extraction['parsed'])['reason']
        if not reason and (not critique or critique.get('parsed')!={'verdict':'accept','errors':[]}):reason='critic_rejected'
        if reason:value['reason']=reason
        else:
            if self.config['task']['kind']=='mind-primary-event':
                fields=annotation_fields(extraction['parsed'],row)
                from prepare_mind_myworld import admit_row
                student,reason=admit_row(dict(row,**fields),self.tokenizer,dict(max_seq_length=4096,generation_max_new_tokens=384,label_tier='model-reviewed-silver'))
                assert reason is None;fields['spans']=student['spans'];value.update(fields)
            elif self.config['task']['kind']=='mind-graph':
                from mind_graph import admit_annotation,compile_indexed_annotation
                annotation=compile_indexed_annotation(row,extraction['parsed']) if self.config['task']['version'].endswith('.index1') else extraction['parsed']
                if '.general1.' in self.config['task']['version']:row=dict(row,task_scope='named_general_kg_v1')
                student,reason=admit_annotation(row,annotation,self.tokenizer)
                assert reason is None
                value['student']=student;value['target']=student['target']
            else:value['target']=extraction['parsed']
            value.update(training_eligible=True,review_status='reviewed')
        value['record_sha256']=digest(compact(value))
        if p.exists():assert json.loads(p.read_text())==value
        else:atomic(p,value)
        return dict(id=id,accepted=value['training_eligible'],reason=value.get('reason'))

    def cache(self,action,key=None,namespace=None,entry=None,ttl=604800,maximum=268435456):
        root=ROOT/'cache';root.mkdir(parents=True,exist_ok=True)
        if action in ('get','put'):
            assert re.fullmatch('[a-f0-9]{64}',key) and re.fullmatch('[a-f0-9]{32}',namespace)
            p=root/namespace/(key+'.json')
            if action=='put':
                assert digest(compact(entry['identity']))==key
                old_size=p.stat().st_size if p.exists() else 0
                created=time.time();atomic(p,dict(created=created,expires=created+ttl,entry=entry,sha256=digest(compact(entry))))
                if self.cache_bytes is not None:
                    self.cache_bytes+=p.stat().st_size-old_size
                    if self.cache_bytes>maximum:self.cache('prune',ttl=ttl,maximum=maximum)
                return dict(stored=True)
            if not p.exists():return None
            try:
                data=json.loads(p.read_text());assert digest(compact(data['entry']))==data['sha256']
            except (ValueError,KeyError,AssertionError):
                p.rename(p.with_suffix('.corrupt-'+str(time.time_ns())));return None
            if time.time()>min(data.get('expires',data['created']+ttl),data['created']+ttl):return None
            p.touch();return data['entry']['result']
        removed=0;files=sorted(root.glob('*/*.json'),key=lambda p:p.stat().st_mtime)
        corrupt=sorted(root.glob('*/*.corrupt-*'),key=lambda p:p.stat().st_mtime)
        total=sum(p.stat().st_size for p in files+corrupt)
        for p in corrupt:
            match=namespace is None or p.parent.name==namespace
            if match and (action=='clear' or action=='prune' and (time.time()-p.stat().st_mtime>ttl or total>maximum)):
                size=p.stat().st_size;p.unlink();removed+=1;total-=size
        for p in files:
            match=namespace is None or p.parent.name==namespace
            try:data=json.loads(p.read_text())
            except ValueError:
                p.rename(p.with_suffix('.corrupt-'+str(time.time_ns())));continue
            if match and (action=='clear' or action=='prune' and (time.time()>data.get('expires',data['created']+ttl) or total>maximum)):
                size=p.stat().st_size;p.unlink();removed+=1;total-=size
        groups={}
        for p in root.glob('*/*.json'):
            data=json.loads(p.read_text());task=data['entry']['identity']['task'];name=task['id']+'@'+task['version']
            item=groups.setdefault(name,dict(namespace=p.parent.name,entries=0,bytes=0));item['entries']+=1;item['bytes']+=p.stat().st_size
        self.cache_bytes=total
        return dict(bytes=total,removed=removed,tasks=groups,quarantined=len(list(root.glob('*/*.corrupt-*'))))

    def audit(self,metadata):
        p=self.output/'job-summary.json'
        if not p.exists():atomic(p,metadata)
        return True

    def checkpoint(self,metadata,attempts):
        status=self.status();step=sum(status['reviewed'].values())
        folder=ROOT/'checkpoints'/self.config['id']/('records-'+str(step)+'-calls-'+str(metadata['calls']))
        marker=folder/'snapshot-ready.json'
        if marker.exists():return dict(path=str(folder),records=step)
        if folder.exists():shutil.rmtree(folder) # Incomplete derived snapshot only.
        folder.mkdir(parents=True)
        shutil.copyfile(self.output/'review-identity.json',folder/'review-identity.json')
        shutil.copytree(self.output/'implementation',folder/'implementation')
        if (self.output/'annotations').exists():shutil.copytree(self.output/'annotations',folder/'annotations')
        committed=set()
        for p in (self.output/'annotations').glob('*.json'):
            annotation=json.loads(p.read_text())
            initial=(annotation.get('extraction') or {}).get('initial_extraction')
            if initial:committed.add(initial.get('request_key'))
            for kind in ('extraction','critique'):
                if annotation.get(kind):committed.add(annotation[kind].get('request_key'))
        for attempt in attempts.values():
            key=attempt['request_key'];namespace=attempt.get('namespace')
            if key in committed or not namespace:continue
            assert re.fullmatch('[a-f0-9]{64}',key) and re.fullmatch('[a-f0-9]{32}',namespace)
            source=ROOT/'cache'/namespace/(key+'.json')
            if source.exists():
                dest=folder/'unfinished-response-cache'/namespace/source.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
        atomic(folder/'progress.json',dict(job=metadata,status=status,attempts=attempts))
        atomic(marker,dict(records=step,calls=metadata['calls'],complete=True))
        return dict(path=str(folder),records=step)

    def freeze(self):
        status=self.status();review_all=self.config.get('selection_mode')=='reviewed'
        progress=status['reviewed'] if review_all else status['accepted']
        assert all(progress[s]>=self.config['targets'][s] for s in SPLITS)
        targets=status['accepted'] if review_all else self.config['targets']
        reviewed=self.output/'dataset';student=self.output/'student'
        if self.config['task']['kind']=='mind-graph':
            if not (student/'data-manifest.json').exists():
                if student.exists():shutil.rmtree(student)
                student.mkdir();buckets={s:[] for s in SPLITS};density=Counter()
                for row in self.queue:
                    p=self.output/'annotations'/(digest(row['id'])+'.json')
                    if not p.exists():continue
                    a=json.loads(p.read_text())
                    if not a['training_eligible']:continue
                    r=a['student'];buckets[r['split']].append(r)
                    density['entity_mentions']+=len(r['target']['entities']);density['relations']+=len(r['target']['relations']);density['negative_documents']+=not bool(r['target']['relations'])
                hashes={}
                for split,rows in buckets.items():
                    p=student/(split+'.jsonl');p.write_text(''.join(compact(r)+'\n' for r in rows));hashes[split]=checksum(p)
                assert {s:len(r) for s,r in buckets.items()}==targets
                from mind_graph import GUIDELINE_VERSION,GUIDELINE_SHA256,FIELDS,PROTOCOL_ID,DECODING_POLICY
                from mind_json import CONTEXT_POLICY
                atomic(student/'data-manifest.json',dict(protocol_id=PROTOCOL_ID,counts=targets,sha256=hashes,privacy='private',label_tier='model-reviewed-silver',
                    guideline_version=GUIDELINE_VERSION,guideline_sha256=GUIDELINE_SHA256,fields=FIELDS,max_seq_length=6144,generation_max_new_tokens=3072,evaluation_batch=1,
                    decoding_policy=DECODING_POLICY,context_policy=CONTEXT_POLICY,source_bank_sha256=checksum(self.output/'input'/'manifest.json'),review_identity_sha256=checksum(self.output/'review-identity.json'),
                    group_overlap_count=0,density=dict(density),trainable=targets['train']>=64 and all(targets[s]>=8 for s in SPLITS[1:]),
                    limitations=['Same-model reviewed silver, not independent human gold.','FineWeb sample fixed-prefix selection; pretraining overlap unknown.','Domain-separated source splits frozen before annotation.','Scores on this silver set must be reported separately from human-reference benchmarks.']))
            m=json.loads((student/'data-manifest.json').read_text())
            for split in SPLITS:assert checksum(student/(split+'.jsonl'))==m['sha256'][split]
            return dict(student=str(student),counts=m['counts'],trainable=m['trainable'])
        if self.config['task']['kind']=='mind-primary-event':
            if not (reviewed/'data-manifest.json').exists():
                if reviewed.exists():
                    shutil.rmtree(reviewed) # Only this job's incomplete derived export.
                counts=Counter()
                for p in (self.output/'annotations').glob('*.json'):
                    a=json.loads(p.read_text());counts[a['split']+':reviewed']+=1;counts[a['split']+':accepted']+=a['training_eligible'];counts[a.get('reason','accepted')]+=1
                    counts['extraction_responses']+='raw_output' in a['extraction'];counts['critique_responses']+=bool(a.get('critique'))
                freeze_dataset(self.output,deepcopy(self.queue),self.bank,self.bank_path,self.identity,self.output/'review-identity.json',counts,targets,allow_incomplete=review_all)
            reviewed_manifest=json.loads((reviewed/'data-manifest.json').read_text())
            if reviewed_manifest.get('trainable') is False:
                return dict(results=str(reviewed),counts=reviewed_manifest['counts'],reviewed=status['reviewed'],trainable=False,reason='insufficient_reviewed_pilot_coverage')
            if not (student/'data-manifest.json').exists():
                if student.exists():
                    shutil.rmtree(student)
                from argparse import Namespace
                from prepare_mind_myworld import main
                main(Namespace(reviewed=reviewed,output=student,base=self.config['base']))
            m=json.loads((student/'data-manifest.json').read_text());assert m['counts']==targets
            reviewed_manifest=json.loads((reviewed/'data-manifest.json').read_text())
            for split in SPLITS:
                assert checksum(reviewed/(split+'.jsonl'))==reviewed_manifest['sha256'][split]
                assert checksum(student/(split+'.jsonl'))==m['sha256'][split]
            return dict(student=str(student),counts=m['counts'],trainable=True)
        if not (reviewed/'data-manifest.json').is_file():
            if reviewed.exists():shutil.rmtree(reviewed)
            reviewed.mkdir();counts={s:0 for s in SPLITS};rows=[]
            for row in self.queue:
                p=self.output/'annotations'/(digest(row['id'])+'.json')
                if not p.exists():continue
                a=json.loads(p.read_text());s=row['split']
                if a['training_eligible'] and counts[s]<targets[s]:rows.append(dict(row,target=a['target']));counts[s]+=1
            (reviewed/'results.jsonl').write_text(''.join(compact(r)+'\n' for r in rows))
            atomic(reviewed/'data-manifest.json',dict(protocol_id='mind-api-json-task-v1',counts=counts,trainable=False,task=self.config['task'],sha256=checksum(reviewed/'results.jsonl'),privacy='private',label_tier='model-reviewed-silver'))
        manifest=json.loads((reviewed/'data-manifest.json').read_text())
        assert manifest['counts']==targets and checksum(reviewed/'results.jsonl')==manifest['sha256']
        return dict(results=str(reviewed),counts=targets,trainable=False)


def main():
    os.umask(0o077);worker=Worker();protocol=sys.stdout
    sys.stdout=sys.stderr
    for line in sys.stdin:
        try:
            request=json.loads(line);op=request.pop('op')
            assert op in ('init','status','next','validate','commit','cache','freeze','audit','checkpoint','quality')
            result=getattr(worker,op)(**request);reply=dict(ok=True,result=result)
        except Exception as e:
            message=str(e);safe=message if re.fullmatch('[A-Za-z0-9_:-]{1,100}',message) else 'private_worker_operation_failed'
            reply=dict(ok=False,error=type(e).__name__+':'+safe)
        protocol.write(compact(reply)+'\n');protocol.flush()


if __name__=='__main__':main()
