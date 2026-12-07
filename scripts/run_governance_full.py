"""Run the frozen full comparison, with private backups and explicit restart support.

Choose batch sizes on dev/engineering probes before invoking this entrypoint.
It never releases the runtime, selects on test quality, or substitutes a sample
for the complete test or training split.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from huggingface_hub import HfApi


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--probe',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--train-batch',type=int,required=True)
    p.add_argument('--accumulation',type=int,required=True)
    p.add_argument('--no-gradient-checkpointing',action='store_true')
    p.add_argument('--eval-batch',type=int,default=32)
    p.add_argument('--repo',default='YOUR_NAMESPACE/w-decision-model-experiments')
    p.add_argument('--model-repo',required=True)
    p.add_argument('--prefix',default='2026-10-21-governance-full')
    p.add_argument('--drive-remote',default='gdrive:W-Decision-Model/2026-10-22-governance-full/final',
        help='Authorized rclone destination for the final verified mirror; set empty to explicitly disable.')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    scripts=Path(__file__).resolve().parent
    manifest=json.loads((args.data/'data-manifest.json').read_text())
    demos=args.probe/'frozen-demonstrations.json';assert demos.is_file()
    assert manifest['group_overlap_count']==0
    api=HfApi();assert api.repo_info(args.repo,repo_type='dataset').private
    if args.drive_remote:
        assert args.drive_remote.split(':',1)[0]+':' in subprocess.check_output(['rclone','listremotes'],text=True,timeout=30).splitlines(), 'Configure the authorized rclone remote before starting.'
    def run(script,*arguments):
        command=[sys.executable,str(scripts/script),*map(str,arguments)]
        print('RUN',command,flush=True);subprocess.run(command,check=True)
    def upload(repo,kind,folder,prefix=''):
        assert api.repo_info(repo,repo_type=kind).private
        for attempt in range(3):
            try:
                c=api.upload_folder(repo_id=repo,repo_type=kind,folder_path=folder,path_in_repo=prefix)
                print('ARCHIVED',repo,c.oid,flush=True);return c.oid
            except Exception:
                if attempt==2:raise
                time.sleep(20)
    def evaluate(name,model=None,mode='generation',track='decision',few=True,batch=None,performance=False):
        destination=args.output/name;data=args.probe if performance else args.data
        split='dev' if performance else 'test';batch=batch or args.eval_batch
        selection=args.probe/('frozen-selection.json' if few else 'frozen-zero-selection.json')
        options=['--data',data,'--output',destination,'--split',split,'--batch',batch,
            '--mode',mode,'--output-mode',track,'--backup-repo',args.repo,
            '--backup-prefix',args.prefix+'/evaluations','--prompt-selection',selection]
        if model:options+=['--model',model]
        if few:options+=['--demonstrations',demos]
        if performance:options+=['--probe-per-task',32]
        if (destination/'run.json').exists():
            saved=json.loads((destination/'run.json').read_text())
            expected={str(options[i])[2:].replace('-','_'):str(options[i+1]) for i in range(0,len(options),2)}
            assert all(str(saved['arguments'].get(k))==v for k,v in expected.items()), 'Completed evaluation configuration changed.'
            assert saved['data_sha256']==hashlib.file_digest((data/(split+'.jsonl')).open('rb'),'sha256').hexdigest()
            assert saved['implementation_sha256']=={n:hashlib.sha256((scripts/n).read_bytes()).hexdigest()
                for n in ('benchmark_governance.py','governance_common.py')}, 'Completed evaluation implementation changed.'
            assert saved['demonstrations_sha256']==hashlib.sha256(json.dumps(json.loads(demos.read_text()) if few else {},sort_keys=True).encode()).hexdigest(), 'Frozen demonstrations changed.'
            assert saved['prompt_selection_sha256']==hashlib.sha256(json.dumps(json.loads(selection.read_text()),sort_keys=True).encode()).hexdigest(), 'Prompt selection changed.'
        else:
            if (destination/'evaluation-progress.json').exists():options+=['--resume']
            run('benchmark_governance.py',*options)
        run('summarize_governance_full.py',destination)
        return json.loads((destination/'summary.json').read_text())
    results={}
    results['original_zero']=evaluate('original-zero-decision',few=False)
    results['original_selected']=evaluate('original-selected-decision')
    results['original_structured']=evaluate('original-selected-structured',track='structured')
    training=args.output/'training';adapter=training/'adapter'
    if not adapter.is_dir():
        options=['--data',args.data,'--output',training,'--batch',args.train_batch,
            '--accumulation',args.accumulation,'--backup-repo',args.repo,
            '--backup-prefix',args.prefix+'/checkpoints/latest']
        if args.no_gradient_checkpointing:options+=['--no-gradient-checkpointing']
        if training.exists():
            checkpoints=sorted((training/'checkpoints').glob('checkpoint-*'),key=lambda x:int(x.name.rsplit('-',1)[1]))
            assert checkpoints and (checkpoints[-1]/'coverage.npy').is_file(), 'Restore a complete optimizer/coverage checkpoint before resuming.'
            options+=['--resume',checkpoints[-1]]
        run('train_governance_full.py',*options)
    trained=json.loads((training/'training.json').read_text())
    assert not trained['probe_only'] and trained['records_seen']==trained['records']
    assert trained['train_sha256']==manifest['sha256']['train']
    assert trained['batch']==args.train_batch and trained['accumulation']==args.accumulation
    assert trained['gradient_checkpointing']==(not args.no_gradient_checkpointing)
    api.create_repo(args.model_repo,repo_type='model',private=True,exist_ok=True)
    (adapter/'README.md').write_text('# Qwen3.5-0.8B governance joint adapter\n\n'
        'Private research adapter: shared language LoRA and typed decision head. '
        'One complete pass over the selected audited governance training records. '
        'Base revision and training coverage are in training.json. '
        'No SOTA or production-readiness claim. Full held-out results are archived separately.\n')
    (adapter/'training.json').write_text(json.dumps(trained,indent=2)+'\n')
    model_revision=upload(args.model_repo,'model',adapter)
    for mode,track in [('generation','decision'),('generation','structured'),('decision','decision')]:
        name='trained-'+mode+'-'+track
        results[name]=evaluate(name,model=adapter,mode=mode,track=track)
    performance={}
    for arm,model,mode in [('original',None,'generation'),('trained-generation',adapter,'generation'),('trained-head',adapter,'decision')]:
        for batch in (1,8,32):
            for repeat in range(3):
                name=f'perf-{arm}-b{batch}-r{repeat}'
                performance[name]=evaluate(name,model=model,mode=mode,batch=batch,performance=True)
    report=dict(full_results=results,dev_performance=performance,training=trained,
        model_repo=args.model_repo,model_revision=model_revision,data_manifest=manifest,drive_destination=args.drive_remote)
    (args.output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# 完整治理模型对照结果','',
        '质量来自冻结的完整测试集；性能重复实验使用 dev 子集。重叠样本的隔离策略见 data manifest。','',
        '| 任务 | 原模型提示词宏 F1 | 训练后语言输出宏 F1 | 决策头宏 F1 |',
        '|---|---:|---:|---:|']
    arms=['original_selected','trained-generation-decision','trained-decision-decision']
    for task in results['original_selected']['tasks']:
        values=[results[a]['tasks'][task]['macro_f1'] for a in arms]
        lines.append('| '+task+' | '+' | '.join(f'{x:.4f}' for x in values)+' |')
    lines+=['','| 模式 | 推理 records/s | 含记录写入/周期备份的 wall records/s | 峰值 reserved GiB |',
        '|---|---:|---:|---:|']
    for a in arms:
        t=results[a]['timing']
        lines.append(f"| {a} | {t['records_per_second']:.2f} | {t['wall_records_per_second']:.2f} | {t['peak_reserved_gib']:.2f} |")
    lines+=['','完整抽取/修复质量、误修复/误合并、格式错误，以及 batch 1/8/32 三次性能重复的详细值见 comparison.json。',
        '',f"已持久化训练进程耗时：{trained['persisted_training_seconds']/3600:.2f} 小时。该值包含检查点等待，不含模型冷加载及会话中断后未保存、需要重算的工作。",'']
    (args.output/'comparison.md').write_text('\n'.join(lines))
    upload(args.repo,'dataset',args.output,args.prefix+'/completed-comparison')
    if args.drive_remote:
        network=['--contimeout','20s','--timeout','60s','--retries','2','--low-level-retries','2']
        subprocess.run(['rclone','copy',str(args.output),args.drive_remote,*network],check=True,timeout=7200)
        subprocess.run(['rclone','check',str(args.output),args.drive_remote,'--one-way',*network],check=True,timeout=1800)
        print('DRIVE_VERIFIED',args.drive_remote,flush=True)
    print('FULL_COMPARISON_COMPLETE; runtime retained',flush=True)


if __name__=='__main__':main()
