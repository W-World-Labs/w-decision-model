"""Freeze a bounded graph experiment; human references and API silver stay distinct."""
import argparse
from collections import Counter
import json
from pathlib import Path
from mind_data import sha,compact,load
from mind_graph import GUIDELINE_VERSION,GUIDELINE_SHA256,load_graph_policy,PROTOCOL_ID,DECODING_POLICY,admit_annotation,decode_generation,graph_sets
from mind_json import CONTEXT_POLICY,unique_object,reject_constant
from prepare_myworld import digest,compact as record_compact
from mind_models import add_model_arguments,model_base,require_training_support,tokenizer_directory,verify_model_config


def main(args):
    require_training_support(args.model_profile)
    args.base=model_base(args.model_profile,args.base)
    model_config=verify_model_config(args.model_profile,args.base)
    from transformers import AutoTokenizer
    from mind_paper import MODULES,FRAMEWORK_SHA256
    tok=AutoTokenizer.from_pretrained(tokenizer_directory(args.base),local_files_only=True,trust_remote_code=False);policy=load_graph_policy();limits=policy['data']
    output=args.output;output.mkdir(parents=True,exist_ok=False)
    previous_groups=set();previous_hashes=set();previous=[]
    for root in args.previous_data:
        m=json.loads((root/'data-manifest.json').read_text());previous.append(dict(path=str(root),manifest_sha256=sha(root/'data-manifest.json')))
        for split,digest_ in m['sha256'].items():
            assert sha(root/(split+'.jsonl'))==digest_
            for row in load(root/(split+'.jsonl')):previous_groups.add(row['group_id']);previous_hashes.add(row['input_sha256'])
    sources=[];exclusions=[];pools={};coverage={};cohorts={};groups={};texts={};buckets={s:[] for s in ('train','dev','calibration','test')}
    roots=((args.reference,'scierc_human_reference'),(args.silver,'fineweb_model_reviewed_silver'),(args.paper,'arxiv_module_model_reviewed_silver'))
    for root,cohort in roots:
        m=json.loads((root/'data-manifest.json').read_text());sources.append(dict(cohort=cohort,path=str(root),manifest_sha256=sha(root/'data-manifest.json'),counts=m['counts'],original_guideline=m['guideline_version']))
        if cohort!='fineweb_model_reviewed_silver':assert m['protocol_id']==PROTOCOL_ID and m['guideline_sha256']==GUIDELINE_SHA256
        for split,digest_ in m['sha256'].items():
            assert sha(root/(split+'.jsonl'))==digest_;rows=load(root/(split+'.jsonl'));assert len(rows)==m['counts'][split];admitted=[]
            for row in rows:
                reason=None
                if split!='train' and (row['group_id'] in previous_groups or row['input_sha256'] in previous_hashes):reason='previously_inspected_group_or_content'
                if cohort!='scierc_human_reference':
                    a=json.loads((root.parent/'annotations'/(digest(row['id'])+'.json')).read_text())
                    assert a['record_sha256']==digest(record_compact({k:v for k,v in a.items() if k!='record_sha256'})) and a['training_eligible'] and a['input_sha256']==row['input_sha256']
                    try:
                        for stage in ('extraction','critique'):
                            response=a[stage];parsed=json.loads(response['raw_output'],object_pairs_hook=unique_object,parse_constant=reject_constant)
                            if parsed!=response['parsed']:raise ValueError('accepted_response_parse_mismatch')
                    except (ValueError,TypeError):reason=reason or 'strict_final_response_json_audit'
                if not reason:
                    scope='scientific_kg_v1' if cohort=='scierc_human_reference' else 'named_general_kg_v1' if cohort=='fineweb_model_reviewed_silver' else row['task_scope']
                    source=dict(row,task_scope=scope,evaluation_cohort=cohort)
                    converted,reason=admit_annotation(source,row['target'],tok)
                    if not reason:
                        assert graph_sets(decode_generation(row_json:=compact(row['target']),source))==graph_sets(decode_generation(compact(converted['target']),source)),'canonical_reprojection_changed_reference_facts'
                        if cohort=='scierc_human_reference':converted.update(label_origin=row['label_origin'],label_tier='upstream_reference')
                        converted['target_reuse_provenance']=dict(source_manifest_sha256=sha(root/'data-manifest.json'),source_target_sha256=digest(row_json))
                        admitted.append(converted)
                if reason:exclusions.append(dict(id=row['id'],split=split,cohort=cohort,reason=reason,input_sha256=row['input_sha256']))
            pools[cohort,split]=sorted(admitted,key=lambda r:(r['input_sha256'],r['id']));coverage[cohort+':'+split]=dict(exported=len(rows),eligible=len(admitted))
    paper_raw=load(args.paper.parent/'input'/'review-queue.jsonl');paper_groups={}
    for split in ('dev','calibration','test'):
        candidates=sorted({r['group_id'] for r in paper_raw if r['split']==split},key=lambda g:digest('mind-paper-eval-v1:'+g))
        assert candidates;paper_groups[split]=set(candidates)
    def append(split,cohort,rows):
        cohorts[cohort+':'+split]=len(rows)
        for row in rows:
            assert groups.setdefault(row['group_id'],split)==split,'group_crosses_partitions'
            assert texts.setdefault(row['input_sha256'],split)==split,'content_crosses_partitions'
            buckets[split].append(row)
    paper_train=pools['arxiv_module_model_reviewed_silver','train'];per_module={name:sorted([r for r in paper_train if r['task_scope']=='paper:'+name],key=lambda r:digest('mind-module-train:'+r['id'])) for name in MODULES}
    chosen=[];paper_visits=Counter()
    while len(chosen)<128 and any(per_module.values()):
        for name in MODULES:
            while per_module[name] and paper_visits[per_module[name][0]['group_id']]>=2:per_module[name].pop(0)
            if per_module[name] and len(chosen)<128:
                row=per_module[name].pop(0);chosen.append(row);paper_visits[row['group_id']]+=1
    assert len(chosen)>=limits['min_paper_silver'] and len({r['group_id'] for r in chosen})>=limits['min_paper_groups'],'insufficient_paper_silver_or_group_coverage'
    human=pools['scierc_human_reference','train'];assert len(human)==limits['reference_counts']['train']
    n=len(human)+len(chosen);assert n<=limits['max_train_per_domain']
    web=pools['fineweb_model_reviewed_silver','train'];pos=[r for r in web if r['target']['relations']];neg=[r for r in web if not r['target']['relations']]
    assert len(pos)>=n//2 and len(neg)>=n-n//2,'insufficient_balanced_web_training_strata'
    append('train','scierc_human_reference',human);append('train','arxiv_module_model_reviewed_silver',chosen);append('train','fineweb_model_reviewed_silver',pos[:n//2]+neg[:n-n//2])
    for split,web_n in dict(dev=16,calibration=8,test=24).items():
        append(split,'scierc_human_reference',pools['scierc_human_reference',split])
        web=pools['fineweb_model_reviewed_silver',split];pos=[r for r in web if r['target']['relations']];neg=[r for r in web if not r['target']['relations']]
        assert len(pos)>=web_n//2 and len(neg)>=web_n//2,'insufficient_fresh_web_evaluation_strata'
        append(split,'fineweb_model_reviewed_silver',pos[:web_n//2]+neg[:web_n//2])
        paper=[r for r in pools['arxiv_module_model_reviewed_silver',split] if r['group_id'] in paper_groups[split]]
        assert len(paper)>=8 and len({r['group_id'] for r in paper})>=2,'insufficient_preselected_paper_evaluation_coverage'
        append(split,'arxiv_module_model_reviewed_silver',paper)
        coverage['paper_frozen_groups:'+split]=dict(groups=len(paper_groups[split]),raw_module_candidates=8*len(paper_groups[split]),admitted_modules=len(paper))
    hashes={}
    for split,rows in buckets.items():
        rows.sort(key=lambda r:digest('mind-balanced-v5:'+r['id']));p=output/(split+'.jsonl');p.write_text(''.join(compact(r)+'\n' for r in rows));hashes[split]=sha(p)
    p=output/'exclusions.jsonl';p.write_text(''.join(compact(r)+'\n' for r in exclusions))
    m=dict(protocol_id=PROTOCOL_ID,decoding_policy=DECODING_POLICY,context_policy=CONTEXT_POLICY,privacy='private',label_tier='mixed_reference_and_silver',counts={k:len(v) for k,v in buckets.items()},sha256=hashes,guideline_version=GUIDELINE_VERSION,guideline_sha256=GUIDELINE_SHA256,
        fields=['head','tail','evidence'],max_seq_length=6144,generation_max_new_tokens=3072,evaluation_batch=1,group_overlap_count=0,sources=sources,cohorts=cohorts,coverage=coverage,previous_release_excluded=previous,
        exclusion_sha256=sha(output/'exclusions.jsonl'),framework_sha256=FRAMEWORK_SHA256,workflow_policy=policy,
        tokenizer_base=args.base,tokenizer_sha256=sha(tokenizer_directory(args.base)/'tokenizer.json'),model_profile=args.model_profile,model_config=model_config,
        training_balance=dict(web=n,paper=n,scientific_reference=len(human),arxiv_module_silver=len(chosen),paper_silver_groups=len({r['group_id'] for r in chosen})),
        auxiliary_unavailable_fields={split:dict(Counter(field for row in rows for field in row.get('auxiliary_unavailable_fields',[]))) for split,rows in buckets.items()},
        module_counts={split:dict(Counter(row.get('task_scope','') for row in rows)) for split,rows in buckets.items()},
        selection='Train:web/paper1:1, web relation-positive/negative1:1; paper module hash-rank round-robin. New web evaluation is relation-stratified; arXiv paper groups chosen from raw source hashes before label admission. No model score selection.',
        limitations=['Paper modules observe abstracts only; not full-PDF or20-dimension learned coverage.','Paper/web automatic labels are same-model-reviewed silver; selection bias and missing reference coverage remain.','Stratified web evaluation differs from earlier cohorts; compare only the new paired original/trained models.','Human SciERC is an internal subset, not official leaderboard data.','Old100arXiv governance cohort is retired for independent acceptance.','Full targets retained; training rotates one relation batch per document visit; report actual stage exposure.'])
    (output/'data-manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(compact(dict(counts=m['counts'],balance=m['training_balance'],cohorts=cohorts,manifest_sha256=sha(output/'data-manifest.json'))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--silver',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--paper',type=Path,required=True);p.add_argument('--previous-data',type=Path,action='append',required=True)
    add_model_arguments(p)
    main(p.parse_args())
