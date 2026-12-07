"""Bounded authorized-host Mind loop; datasets, weights and records stay local."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import time
from backup_private import deploy_source, ssh_args
from mind_backup import copy_run_metadata
from mind_models import MODEL_PROFILES,add_model_arguments,model_base,require_training_support

GPU_UUID=os.environ.get('MIND_GPU_UUID','')
GPU_ROOT=Path('/private/decision-runs/runtime')
FILES=('train_mind.py','mind_decision.py','clef_schema.py','mind_models.py','mind_data.py','mind_myworld.py','mind_graph.py','mind_json.py','mind_paper.py','mind_pointer.py','setup_mind.py','mind_backup.py','backup_private.py','prepare_myworld.py','prepare_mind_myworld.py','prepare_mind_graph_training.py','collect_mind_fineweb.py','mind_arxiv_benchmark.py','mind_loop.py')


def read(path):return json.loads(path.read_text())

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
    return h.hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(path)


def loop_action(path,loop_id,started):
    if not path.exists():return {}
    action=read(path)
    if action.get('loop_id')==loop_id:return action
    if action.get('loop_id') is None and action.get('time',0)>=started:
        action['loop_id']=loop_id;write(path,action);return action
    return {}


def gate(results,split,rules):
    original=results['original-'+split];generation=results['trained-generation-'+split];pointer=results['trained-pointer-'+split]
    if 'relation' in generation:
        checks=dict(relation_gain=generation['relation']['f1']>=original['relation']['f1']+(rules['dev_gain'] if split=='dev' else 0),
            entity_retention=generation['entity']['f1']>=original['entity']['f1'],
            coreference_retention=generation['coreference']['f1']>=original['coreference']['f1'],
            invalid_outputs=generation['counts']['invalid_or_missing']<=original['counts']['invalid_or_missing'])
        if rules.get('constrained_json'):
            checks.update(json_schema=generation['normalized_json_schema_valid_rate']==1,relation_references=generation['normalized_referential_valid_rate']==1,no_output_caps=generation['hit_token_limit']==0)
            for cohort,result in generation.get('by_cohort',{}).items():
                reference=original['by_cohort'][cohort]
                checks[cohort+'_relation_retention']=result['relation']['f1']>=reference['relation']['f1']
                checks[cohort+'_entity_retention']=result['entity']['f1']>=reference['entity']['f1']
            for module,result in generation.get('by_module',{}).items():
                reference=original['by_module'][module]
                for component in ('entity','relation'):
                    if reference[component]['tp']+reference[component]['fn']:
                        checks[module+'_'+component+'_retention']=result[component]['f1']>=reference[component]['f1']
        return dict(passed=all(checks.values()),checks=checks,generation_f1=generation['relation']['f1'],
            original_f1=original['relation']['f1'],pointer_f1=pointer['span_f1'],pointer_null_fp_rate=None,
            selection_score=generation['relation']['f1']+.5*generation['entity']['f1'],
            scope='Complete graph generation gates. Auxiliary one-edge pointer does not select graph candidates; smoke promotion remains forbidden.')
    nulls=sum(pointer['counts'].get(f+':reference_null',0) for f in ('actor','date','place'))
    checks=dict(generation_gain=generation['span_f1']>=original['span_f1']+(rules['dev_gain'] if split=='dev' else 0),
        record_exact=generation['record_exact']>=original['record_exact'],
        invalid_outputs=generation['counts']['invalid_or_missing']<=original['counts']['invalid_or_missing'],
        pointer_retention=pointer['span_f1']>=rules['pointer_retention']*original['span_f1'],
        pointer_null_fp=pointer['counts'].get('null_field_false_positives',0)/max(1,nulls)<=rules['max_null_fp'])
    return dict(passed=all(checks.values()),checks=checks,generation_f1=generation['span_f1'],pointer_f1=pointer['span_f1'],
        original_f1=original['span_f1'],pointer_null_fp_rate=pointer['counts'].get('null_field_false_positives',0)/max(1,nulls),
        selection_score=generation['span_f1']+.5*pointer['span_f1'])


def remote_run(root,resume=False):
    os.umask(0o077);plan=read(root/'plan.json');ledger_path=root/'loop.json'
    require_training_support(plan['model_profile'])
    assert plan['base_model_id']==MODEL_PROFILES[plan['model_profile']]['model_id'],'Frozen model profile changed'
    lock=(root/'scheduler.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if ledger_path.exists():
        assert resume and read(ledger_path)['status'] in ('paused','failed'),'Existing loop must be paused before reconciliation.'
    assert plan['gpu_uuid']==GPU_UUID and 1<=plan['max_rounds']<=2 and 1<=plan['steps']<=120
    for name,digest in plan['code_sha256'].items():assert sha(root/'source'/name)==digest,'Frozen code changed'
    data=Path(plan['data']);manifest=read(data/'data-manifest.json');assert sha(data/'data-manifest.json')==plan['manifest_sha256']
    groups={};content={}
    for split,digest in manifest['sha256'].items():
        assert sha(data/(split+'.jsonl'))==digest
        rows=[json.loads(line) for line in (data/(split+'.jsonl')).read_text().splitlines()]
        assert len(rows)==manifest['counts'][split]
        for row in rows:
            assert groups.setdefault(row['group_id'],split)==split,'Group crosses partitions'
            assert content.setdefault(row['input_sha256'],split)==split,'Content crosses partitions'
    ledger=read(ledger_path) if resume else dict(id=plan['id'],job_id=plan['job_id'],protocol_id=manifest['protocol_id'],status='running',stage='preparing',created=time.time(),updated=time.time(),
        counts=manifest['counts'],source_manifest_sha256=plan['manifest_sha256'],rounds=[],history=[],weights_uploaded=False,requested_steps=plan['steps'],
        message='Frozen data and split hashes verified; preparing original baseline.',max_rounds=plan['max_rounds'])
    ledger['storage_policy']='local_only'
    if resume:
        ledger.update(status='running',rounds=[],resume_count=ledger.get('resume_count',0)+1)
        ledger['scheduler_amendment']=read(root/'scheduler-amendment.json')
    maximum=ledger.get('scheduler_amendment',{}).get('max_rounds',plan['max_rounds'])
    assert 1<=maximum<=2;ledger['max_rounds']=maximum
    if manifest['protocol_id']=='mind-knowledge-graph-v3':
        assert plan['purpose']=='pipeline-smoke' and plan['steps']==maximum==1,'Graph pilot is one-step/one-round only; no quality promotion authorized.'
    if manifest['protocol_id']=='mind-knowledge-graph-v5':
        assert plan['steps']>=20 and maximum==1 and manifest['decoding_policy']=='indexed_heads_lmfe_v2','V5 uses one fixed multi-step recipe and frozen decoding policy.'
    deadline=time.monotonic()+max(0,plan['max_minutes']*60-(time.time()-ledger['created']))
    def state(stage,**values):
        if ledger.get('stage')!=stage:ledger['history'].append(dict(stage=stage,time=time.time()));ledger['history']=ledger['history'][-64:]
        ledger.update(stage=stage,updated=time.time(),**values);write(ledger_path,ledger)
    def control(child=None):
        if time.monotonic()>deadline:raise TimeoutError('loop_wall_time_limit')
        action=read(root/'control.json').get('action') if (root/'control.json').exists() else None
        if action=='cancel':raise InterruptedError('cancelled_by_user')
        if action=='pause' and child is None:
            previous=ledger['stage'];state('paused',status='paused',message='Paused between stages; GPU lock released.')
            while (read(root/'control.json').get('action') if (root/'control.json').exists() else None)=='pause':
                if time.monotonic()>deadline:raise TimeoutError('loop_wall_time_limit')
                time.sleep(1)
            state(previous,status='running');control()
    def launch(name,stage,null_weight=1,candidate=None):
        control();output=root/name
        if output.exists() and (output/'summary.json').is_file():
            assert read(root/(name+'-exit.json'))['exit_code']==0,'Completed phase exit not verified'
            identity=read(output/'run-identity.json');assert identity['data']==manifest
            for file,digest in identity['code_sha256'].items():assert sha(root/'source'/file)==digest,'Phase source changed'
            return read(output/'summary.json')
        assert not output.exists(),'Partial phase requires operator reconciliation'
        common=[str(GPU_ROOT/'.venv/bin/python'),'-u',str(root/'source/train_mind.py'),'--model-profile',plan['model_profile'],'--base',plan['base'],
            '--source-manifest',plan['base_manifest'],'--source-description',plan['base_description'],'--data',plan['data'],
            '--output',str(output),'--stage',stage,'--steps',str(plan['steps']),'--batch','1','--accumulation','8',
            '--max-minutes',str(plan.get('max_training_minutes',30)),'--checkpoint-steps',str(plan.get('checkpoint_steps',40)),
            '--max-gpu-temperature',str(plan.get('max_gpu_temperature_c',80)),'--gradient-checkpointing','--local-weights-until-pass','--null-loss-weight',str(null_weight)]
        if stage in ('candidate','accept'):common+=['--baseline-run',plan.get('baseline_run',str(root/'baseline'))]
        if candidate:common+=['--candidate',str(candidate)]
        gpu_lock=Path('/private/decision-runs/decision-bench-20261004/gpu.lock').open('a')
        idle_samples=0
        while True:
            control()
            try:fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:state('waiting_gpu',message='Waiting for our advisory GPU lock.');time.sleep(5);continue
            info=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
            assert info[0].strip()==GPU_UUID
            resources=plan.get('workflow_policy',{}).get('training',{})
            safe=int(info[1])<=resources.get('max_shared_memory_mib',2048) and int(info[2])<=resources.get('max_start_utilization',20) and int(info[3])<=resources.get('max_start_temperature_c',70)
            idle_samples=idle_samples+1 if safe else 0
            if idle_samples>=2:break
            fcntl.flock(gpu_lock,fcntl.LOCK_UN);state('waiting_gpu',message='Waiting for sufficient free GPU memory.');time.sleep(5)
        state({'baseline':'baselining','candidate':'training','accept':'accepting_test'}[stage],current_run=name,
            progress=None,message='Original BF16 baseline' if stage=='baseline' else 'Training and development evaluation' if stage=='candidate' else 'One frozen candidate test acceptance')
        child=None;started=time.monotonic();env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',UNSLOTH_COMPILE_DISABLE='1')
        env['PATH']=str(GPU_ROOT/'.venv/bin')+':'+env.get('PATH','')
        if manifest['protocol_id']=='mind-knowledge-graph-v5':env['MIND_DECODE_DEPS']=str(GPU_ROOT/'decode-deps/lmfe-817f944')
        try:
            with (root/(name+'.log')).open('w') as log:
                command=['timeout','--signal=TERM','--kill-after=20',str(plan.get('max_phase_minutes',45)*60)]+common
                child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                state(ledger['stage'],pid=child.pid)
                while child.poll() is None:
                    control(child)
                    if time.monotonic()-started>plan.get('max_phase_minutes',45)*60:raise TimeoutError('phase_wall_time_limit')
                    progress=None
                    if (output/'progress.jsonl').exists():
                        lines=(output/'progress.jsonl').read_text().splitlines()
                        if lines:progress=json.loads(lines[-1])
                    log_path=root/(name+'.log')
                    with log_path.open('rb') as f:f.seek(max(0,log_path.stat().st_size-16384));tail=f.read().decode('utf-8',errors='replace')
                    evaluation=re.findall(r'MIND_EVAL ([A-Za-z0-9_-]+) (\d+) (\d+)',tail)
                    if evaluation:
                        label,done,total=evaluation[-1]
                        progress=dict(progress or {},evaluation=dict(name=label,done=int(done),total=int(total)))
                    state(ledger['stage'],progress=progress,phase_seconds=time.monotonic()-started)
                    time.sleep(5)
                write(root/(name+'-exit.json'),dict(exit_code=child.returncode,seconds=time.monotonic()-started))
                assert child.returncode==0,'phase_failed_'+name
        finally:
            if child is not None and child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
            fcntl.flock(gpu_lock,fcntl.LOCK_UN);gpu_lock.close()
        return read(output/'summary.json')
    try:
        state('preparing')
        reused=plan.get('reuse_candidate')
        if reused:
            candidate=Path(reused);identity=read(candidate/'run-identity.json');training=read(candidate/'training.json');reload_check=read(candidate/'reload-verification.json')
            assert identity['data']==manifest and training['steps']==plan['steps']==120 and training['stop_reason']=='completed'
            assert reload_check['exact_predictions_match'] and reload_check['generation_raw_text_match']
            original=Path(plan['baseline_run']);assert read(original/'run-identity.json')['data']==manifest
            summary=dict(results={name:read(candidate/name/'metrics.json') for name in ('original-dev','trained-generation-dev','trained-pointer-dev')})
            g=gate(summary['results'],'dev',plan['gates']);g['checks'].update(full_steps=True,reload=True);g['passed']=all(g['checks'].values())
            ledger['rounds'].append(dict(round=1,dev=g,steps=training['steps'],peak_reserved_gib=training['peak_reserved_gib'],reused_candidate=str(candidate),rationale='Local-only continuation; completed training and development outputs reused unchanged.'))
            ledger['reuse_provenance']=dict(candidate=str(candidate),baseline=str(original),training_sha256=sha(candidate/'training.json'),reload_sha256=sha(candidate/'reload-verification.json'))
        elif plan.get('reuse_training_candidate'):
            original=Path(plan['baseline_run']);assert read(original/'run-identity.json')['data']==manifest
            assert read(original/'summary.json')['stage']=='baseline'
            ledger['reuse_training_candidate']=plan['reuse_training_candidate']
        else:baseline=launch('baseline','baseline')
        ledger['baseline_complete']=True
        # Candidate selection and second-round decision use dev results only.
        for index,null_weight in enumerate(() if reused else (1,2)[:maximum],1):
            summary=launch('round-'+str(index),'candidate',null_weight,candidate=plan.get('reuse_training_candidate'))
            g=gate(summary['results'],'dev',plan['gates']);training=read(root/('round-'+str(index))/'training.json')
            if training['steps']!=plan['steps']:raise RuntimeError('training_stopped_early')
            reload_check=read(root/('round-'+str(index))/'reload-verification.json')
            g['checks']['full_steps']=training['steps']==plan['steps'];g['checks']['reload']=summary['reload_verified'] and reload_check['generation_raw_text_match'];g['passed']=all(g['checks'].values())
            ledger['rounds'].append(dict(round=index,dev=g,steps=training['steps'],peak_reserved_gib=training['peak_reserved_gib'],
                rationale='Frozen initial balanced recipe' if index==1 else 'First round failed dev gates; double null BCE weight only.'))
            state('evaluating_dev',round=index,message='Development gates evaluated; test labels not used for selection.')
            if g['passed']:break
        selected=max(ledger['rounds'],key=lambda r:(r['dev']['passed'],r['dev']['selection_score'],-(r['dev']['pointer_null_fp_rate'] or 0)))
        ledger['selected_round']=selected['round'];write(root/'selection.json',dict(selected_round=selected['round'],basis='development-only',rounds=ledger['rounds']))
        # The authorized V5 experiment has one fixed recipe. Evaluate that
        # candidate once even when development fails; promotion still requires
        # both development and test gates. Never use its test to choose a retry.
        selected_candidate=Path(reused) if reused else root/('round-'+str(selected['round']))
        acceptance=launch('acceptance','accept',candidate=selected_candidate)
        reload_check=read(root/'acceptance/reload-verification.json')
        final_gate=gate(acceptance['results'],'test',plan['gates']);final_gate['checks']['development_passed']=selected['dev']['passed'];final_gate['checks']['reload']=acceptance['reload_verified'] and reload_check['generation_raw_text_match']
        final_gate['checks']['quality_experiment']=plan.get('purpose','quality-experiment')=='quality-experiment'
        final_gate['passed']=all(final_gate['checks'].values())
        ledger.update(test=final_gate,results=acceptance['results'],reload_verified=acceptance['reload_verified'])
        metadata=root/'loop-metadata';metadata.mkdir();write(metadata/'result.json',ledger);shutil.copyfile(root/'plan.json',metadata/'plan.json');shutil.copyfile(root/'selection.json',metadata/'selection.json')
        if (root/'scheduler-amendment.json').exists():shutil.copyfile(root/'scheduler-amendment.json',metadata/'scheduler-amendment.json')
        write(metadata/'storage.json',dict(policy='local_only',weights_uploaded=False))
        if final_gate['passed']:
            state('archiving_local',message='Frozen dev/test gates passed; retaining selected model locally. GPU lock released.')
            release=root/'accepted-model';shutil.copytree(selected_candidate/'adapter',release)
            shutil.copytree(root/'acceptance',release/'evaluation',ignore=shutil.ignore_patterns('data','source'))
            shutil.copyfile(root/'source/third-party-mind.md',release/'third-party-mind.md')
            title='Mind '+plan['base_model_id'].split('/')[-1]+' '+('knowledge-graph pilot' if manifest['protocol_id']=='mind-knowledge-graph-v5' else 'MyWorld API-1000')
            card=f'''# {title}\n\n[中文说明](README.zh-CN.md)\n\nExperimental private extraction candidate. Original {plan['base_model_id']} BF16 (profile: {plan['model_profile']}), shared LoRA + Clef status head + span pointer. Dataset evidence tiers and per-cohort scores remain separate in evaluation records.\n\nFrozen split counts: {manifest['counts']}. Selected round {selected['round']} using dev only. Primary test F1: original {final_gate['original_f1']:.4f}, generation {final_gate['generation_f1']:.4f}; auxiliary ONE-edge pointer F1 {final_gate['pointer_f1']:.4f}. Complete graph F1 scores raw claims, including invalid/duplicate penalties; normalized JSON compliance is reported separately. Reload outputs verified. Automatic labels are silver, not human gold or production acceptance. See evaluation and third-party notices. No public distribution authorized.\n'''
            (release/'README.md').write_text(card);(release/'README.zh-CN.md').write_text(f'# Mind {plan["base_model_id"]} 私有实验模型\n\n[English model card](README.md)\n\n数据为自动审校银标，非人工金标。开发集选择候选，仅选定候选做测试；通过本轮实验门槛后归档，不代表生产可用。完整成绩和来源见英文模型卡及evaluation目录。\n')
            write(release/'file-manifest.json',{str(p.relative_to(release)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in release.rglob('*') if p.is_file()})
            write(release/'storage.json',dict(policy='local_only',weights_uploaded=False))
        else:state('retained_local',message='Quality gates failed; weights and diagnostics remain local.')
        state('complete' if final_gate['passed'] else 'retained_local',status='complete' if final_gate['passed'] else 'rejected',
            message='Selected model and records retained locally.' if final_gate['passed'] else 'Bounded loop finished; model and records remain local because quality gates failed.',finished=time.time(),local_records_complete=True)
        write(metadata/'result.json',ledger)
    except Exception as e:
        current=ledger.get('current_run');partial=root/current if current else None
        if partial and partial.is_dir():
            try:
                folder=copy_run_metadata(partial,root/'failure-records'/('attempt-'+str(ledger.get('resume_count',0))))
                log=root/(current+'.log')
                if log.exists():shutil.copyfile(log,folder/'phase.log')
                write(folder/'storage.json',dict(policy='local_only'))
            except Exception as diagnostic_error:ledger['diagnostic_snapshot_error']=type(diagnostic_error).__name__
        state('cancelled' if isinstance(e,InterruptedError) else 'failed',status='cancelled' if isinstance(e,InterruptedError) else 'failed',
            message=str(e) if re.fullmatch('[A-Za-z0-9_ -]{1,120}',str(e)) else type(e).__name__,finished=time.time())
    finally:
        folder=root/'final-status';folder.mkdir(exist_ok=True);write(folder/'loop.json',ledger);write(folder/'storage.json',dict(policy='local_only'))
        write(root/'loop-finished.json',dict(status=ledger['status'],time=time.time()))


def workstation(args):
    require_training_support(args.model_profile)
    args.base=model_base(args.model_profile,args.base)
    model_id=MODEL_PROFILES[args.model_profile]['model_id'];model_name=model_id.split('/')[-1]
    args.source_manifest=args.source_manifest or str(GPU_ROOT/(model_name+'-verified.json'))
    args.source_description=args.source_description or str(GPU_ROOT/(model_name+'-source.json'))
    os.umask(0o077);args.state.mkdir(parents=True,exist_ok=True)
    lease=(args.state/'training-loop.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ssh=ssh_args(args.ssh_config,args.host)
    def remote(code,timeout=60):
        for attempt in range(3):
            try:return subprocess.run(ssh+['python3 -'],input=code,capture_output=True,text=True,check=True,timeout=timeout).stdout
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
                if attempt==2:raise
                time.sleep(2)
    root=args.run;assert root.startswith(str(GPU_ROOT/'run/')) and '..' not in Path(root).parts
    existing=json.loads(remote(f"from pathlib import Path\nimport json\np=Path({root!r})/'plan.json'\nprint(p.read_text() if p.exists() else 'null')\n"))
    if existing is not None:
        for key,value in dict(model_profile=args.model_profile,base_model_id=model_id,base=args.base,
                              base_manifest=args.source_manifest,base_description=args.source_description,data=args.data).items():
            assert existing[key]==value,('Frozen plan changed; use a fresh run directory',key)
    started=time.time();source_deployed=False
    files={name:(Path(__file__).parent/name).read_text() for name in FILES}
    files['third-party-mind.md']=(Path(__file__).parents[1]/'THIRD_PARTY_NOTICES.md').read_text()
    project=Path(__file__).parents[1]
    for source,target in (('requirements/training.txt','training-requirements.txt'),('third-party/clef/LICENSE-APACHE-2.0','clef-LICENSE'),('third-party/clef/NOTICE.md','clef-NOTICE.md')):
        files[target]=(project/source).read_text()
    from mind_graph import load_graph_policy
    policy=load_graph_policy()
    files['paper-framework.json']=(Path(__file__).parents[1]/'benchmarks/mind-paper-framework-v1.json').read_text()
    files['workflow-policy.json']=json.dumps(dict(protocol_id='mind-knowledge-graph-v5',execution=policy),ensure_ascii=False,indent=2)+'\n'
    if args.wait_annotation and existing is None:
        assert args.reference and args.web_silver and args.previous_data and args.steps>=20 and args.max_rounds==1
        waiting=dict(id=Path(root).name,job_id=args.job_id,protocol_id='mind-knowledge-graph-v5',status='waiting',stage='waiting_annotation',created=started,
            rounds=[],requested_steps=args.steps,max_rounds=1,weights_uploaded=False,message='Waiting for complete reviewed local data; GPU not reserved.')
        deadline=time.monotonic()+min(args.annotation_wait_minutes,policy['annotation']['max_wait_minutes'])*60
        while True:
            if time.monotonic()>deadline:
                write(args.state/'training-loop.json',dict(waiting,status='failed',stage='annotation_blocked',updated=time.time(),message='annotation_wait_window_ended_no_gpu_started'));return
            action=loop_action(args.state/'training-loop-action.json',Path(root).name,started);current=action.get('action')
            if current=='cancel':
                write(args.state/'training-loop.json',dict(waiting,status='cancelled',stage='cancelled',updated=time.time(),message='Cancelled before GPU allocation.'));return
            job=read(args.state/(args.job_id+'.job.json'))
            waiting.update(status='paused' if current=='pause' else 'waiting',updated=time.time(),observed_at=time.time(),annotation_status=job['status'])
            write(args.state/'training-loop.json',waiting)
            if current!='pause' and job['status']=='complete':
                if not job.get('export',{}).get('trainable'):
                    write(args.state/'training-loop.json',dict(waiting,status='failed',stage='annotation_blocked',message='reviewed_data_not_trainable'));return
                break
            if job['status'] in ('failed','cancelled','needs_review','budget_exceeded'):
                write(args.state/'training-loop.json',dict(waiting,status='failed',stage='annotation_blocked',message='Annotation needs attention; no GPU training started.'));return
            time.sleep(5)
        deploy_source(ssh,root+'/source',files);source_deployed=True
        command=[str(GPU_ROOT/'.venv/bin/python'),root+'/source/prepare_mind_graph_training.py','--model-profile',args.model_profile,'--base',args.base,'--silver',args.web_silver,'--paper',job['export']['student'],'--reference',args.reference,'--output',args.data]
        for previous in args.previous_data:command+=['--previous-data',previous]
        result=subprocess.run(ssh+[shlex.join(command)],capture_output=True,text=True,timeout=180)
        if result.returncode:
            write(args.state/'training-loop.json',dict(waiting,status='failed',stage='annotation_blocked',updated=time.time(),message='Frozen cohort preparation failed; no GPU training started.'))
            raise RuntimeError('graph_cohort_preparation_failed')
    plan=dict(id=Path(root).name,job_id=args.job_id,data=args.data,base=args.base,model_profile=args.model_profile,base_model_id=model_id,
        base_manifest=args.source_manifest,base_description=args.source_description,gpu_uuid=GPU_UUID,
        max_rounds=args.max_rounds,steps=args.steps,max_minutes=120,purpose='pipeline-smoke' if args.steps<=2 else 'quality-experiment',gates=dict(dev_gain=.02,pointer_retention=.9,max_null_fp=.2),
        code_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()},
        weights_policy='All owned/local weights and records remain local; no cloud uploads.',storage_policy='local_only')
    if args.reuse_candidate:
        assert not args.wait_annotation and args.baseline_run and args.steps==120 and args.max_rounds==1
        plan.update(reuse_candidate=args.reuse_candidate,baseline_run=args.baseline_run)
    if existing is None:
        manifest=json.loads(remote(f"from pathlib import Path\nimport json,hashlib\np=Path({args.data!r})/'data-manifest.json'\nprint(json.dumps(dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),protocol_id=json.loads(p.read_text())['protocol_id'])))\n"));plan['manifest_sha256']=manifest['sha256']
        if manifest['protocol_id']=='mind-knowledge-graph-v5':
            rules=policy['training'];assert 20<=args.steps<=rules['steps'] and args.max_rounds==rules['rounds']
            plan.update(workflow_policy=policy,gates=policy['gates'],max_minutes=rules['max_loop_minutes'],
                max_training_minutes=rules['max_training_minutes'],max_phase_minutes=rules['max_phase_minutes'],
                checkpoint_steps=rules['checkpoint_steps'],max_gpu_temperature_c=rules['max_gpu_temperature_c'])
        if not source_deployed:deploy_source(ssh,root+'/source',files)
        remote(f"from pathlib import Path\nimport json,subprocess,os\nos.umask(0o077)\nr=Path({root!r})\n(r/'plan.json').write_text(json.dumps({plan!r},ensure_ascii=False)+'\\n')\nlog=(r/'scheduler.log').open('a')\np=subprocess.Popen(['python3',str(r/'source/mind_loop.py'),'--remote','--run',str(r)],stdout=log,stderr=log,start_new_session=True,env=dict(os.environ,MIND_GPU_UUID={GPU_UUID!r}))\n(r/'scheduler.pid').write_text(str(p.pid))\nprint(json.dumps(dict(pid=p.pid)))\n")
    until=time.monotonic()+130*60;last_action=None
    while time.monotonic()<until:
        action_path=args.state/'training-loop-action.json'
        if action_path.exists():
            action=loop_action(action_path,Path(root).name,started)
            if action and action!=last_action:
                remote(f"from pathlib import Path\nPath({(root+'/control.json')!r}).write_text({json.dumps(action)!r})\n");last_action=action
        result=json.loads(remote(f"from pathlib import Path\nimport json\np=Path({(root+'/loop.json')!r})\nprint(p.read_text() if p.exists() else '{{}}')\n"))
        if result:
            result['observed_at']=time.time();result['storage_policy']='local_only'
            write(args.state/'training-loop.json',result)
            if result['status'] in ('complete','rejected','failed','cancelled'):
                result.update(local_records_complete=True,observed_at=time.time());write(args.state/'training-loop.json',result)
                print(json.dumps(dict(status=result['status'],selected_round=result.get('selected_round'),weights_uploaded=False)));return
        time.sleep(5)
    raise TimeoutError('workstation_loop_window')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--remote',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--run',required=True)
    p.add_argument('--state',type=Path);p.add_argument('--ssh-config',type=Path);p.add_argument('--host',default='authorized-gpu')
    p.add_argument('--job-id');p.add_argument('--data');p.add_argument('--reuse-candidate');p.add_argument('--baseline-run')
    add_model_arguments(p)
    p.add_argument('--source-manifest');p.add_argument('--source-description')
    p.add_argument('--wait-annotation',action='store_true');p.add_argument('--reference');p.add_argument('--annotation-wait-minutes',type=float,default=120)
    p.add_argument('--web-silver');p.add_argument('--previous-data',action='append')
    p.add_argument('--steps',type=int,default=1);p.add_argument('--max-rounds',type=int,default=1)
    args=p.parse_args()
    if not args.remote:require_training_support(args.model_profile)
    assert re.fullmatch(r'GPU-[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}',GPU_UUID),'Set MIND_GPU_UUID to the explicitly authorized device UUID.'
    if args.remote:
        try:remote_run(Path(args.run),resume=args.resume)
        except Exception as e:
            root=Path(args.run)
            if not (root/'loop.json').exists():
                write(root/'loop.json',dict(id=root.name,status='failed',stage='failed',message=type(e).__name__,updated=time.time()))
                write(root/'loop-finished.json',dict(status='failed'))
            raise
    else:
        assert args.state and args.ssh_config and re.fullmatch('[A-Za-z0-9_.-]+',args.host)
        assert re.fullmatch('[a-f0-9]{32}',args.job_id)
        for value in (args.reuse_candidate,args.baseline_run):
            if value:assert value.startswith(str(GPU_ROOT/'run/')) and '..' not in Path(value).parts
        assert args.data.startswith('/private/decision-data/')
        assert 1<=args.steps<=120 and 1<=args.max_rounds<=2
        assert 0<args.annotation_wait_minutes<=240
        workstation(args)


if __name__=='__main__':main()
