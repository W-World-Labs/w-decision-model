"""Bounded 4B multi-task distillation plus visual consequence/failure-state training.

Select on fixed development metrics; freeze selection before final text and new
visual tests. Original data labels remain authoritative where teacher disagrees.
"""
import os
import gc
import hashlib
import json
from pathlib import Path
import random
import shutil
import time
from mind_decision import DecisionModel,DecisionTrainer
import torch
from transformers import TrainingArguments,TrainerCallback,set_seed
from PIL import Image
import train_tetris as game_eval
from train_pilot import collect_logits,score
from tetris_game import WIDTH,HEIGHT,SHAPES,teacher,value,drop,render,question,board_key
from prepare_tetris_optimization import record

ROOT=Path('/content/multitask-run');DATA=Path('/content/optimization-data');TEXT=Path('/content/text-data')


def rows(root,split):return [json.loads(l) for l in (root/f'{split}.jsonl').read_text().splitlines()]


def load(path):
    model,processor=DecisionModel.from_pretrained(model_name=str(path),max_seq_length=4096,load_in_4bit=True)
    for name,param in model.named_parameters():param.requires_grad_(name.startswith('head.') or 'lora_' in name)
    assert not any(p.requires_grad for n,p in model.named_parameters() if '.visual.' in n)
    DecisionModel.for_inference(model)
    return model,processor


class StepTimer(TrainerCallback):
    def __init__(self):self.times=[];self.windows=[];self.start=None
    def on_step_begin(self,args,state,control,**kwargs):
        torch.cuda.synchronize();self.start=time.monotonic();self.wall_start=time.time()
    def on_step_end(self,args,state,control,**kwargs):
        torch.cuda.synchronize();self.times.append(time.monotonic()-self.start);self.windows.append([self.wall_start,time.time()])


def prepare(model,processor,records):
    inputs=[]
    for r in records:
        item={k:r[k] for k in ('state','questions','gold')}
        if 'image' in r:item['images']=[Image.open(DATA/r['image']).convert('RGB')]
        inputs.append(item)
    items,report=DecisionModel.build_dataset(inputs,processor,model)
    assert not report['skipped'] and not report['truncated'],report
    return items,report


def train(model,processor,records,destination,steps,batch=16,benchmark=False,prepared=None,discard_steps=2):
    if os.environ.get('DECISION_CHECKPOINTING')=='0':model.encoder.gradient_checkpointing_disable()
    items,report=prepared if prepared is not None else prepare(model,processor,records)
    timer=StepTimer();torch.cuda.reset_peak_memory_stats()
    trainer=DecisionTrainer(model=model,processing_class=processor,train_dataset=items,callbacks=[timer],
        args=TrainingArguments(output_dir=str(destination/'checkpoints'),per_device_train_batch_size=batch,
            gradient_accumulation_steps=64//batch,max_steps=steps,warmup_steps=min(15,steps//5),learning_rate=1e-4,
            dataloader_num_workers=2,dataloader_pin_memory=True,
            lr_scheduler_type='cosine',weight_decay=.01,bf16=True,logging_steps=10,save_strategy='no',report_to='none',seed=3407))
    metrics=trainer.train().metrics
    timing={'checkpointing':bool(model.encoder.is_gradient_checkpointing),'batch':batch,'accumulation':64//batch,'step_seconds':timer.times,'step_unix_windows':timer.windows,
        'discard_steps':discard_steps,'steady_records_per_second':64*(len(timer.times)-discard_steps)/sum(timer.times[discard_steps:]),
        'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30}
    if not benchmark:model.save_pretrained(str(destination/'adapter'))
    (destination/'training.json').write_text(json.dumps({'metrics':metrics,'build_report':report,'throughput':timing,
        'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'rows':len(records),'encoded_records':len(items),'visual_rows':sum('image' in r for r in records),'steps':steps,'effective_batch':64,
        'learning_rate':1e-4,'train_ids':[r['id'] for r in records]},indent=2))
    DecisionModel.for_inference(model)
    return timing


def tune(path,records):
    saved=ROOT/'throughput.json'
    if os.environ.get('DECISION_RESUME_BASELINE')=='1' and saved.exists():
        prior=json.loads(saved.read_text())
        assert 'same 384 records' in prior['policy'], 'Cannot reuse the discarded unequal-sample scan'
        if os.environ.get('DECISION_BATCH'):assert int(os.environ['DECISION_BATCH'])==prior['selected']['batch'], 'Cached timing uses a different microbatch'
        assert prior['selected'].get('checkpointing',True)==(os.environ.get('DECISION_CHECKPOINTING')!='0'), 'Cached timing uses a different checkpointing mode'
        return prior['selected']['batch']
    # Every timed trial consumes the same complete 384-record dataset exactly once.
    rng=random.Random(913);records=rng.sample([r for r in records if 'image' in r],192)+rng.sample([r for r in records if 'image' not in r],192)
    rng.shuffle(records);trials=[];prepared=None
    batches=(int(os.environ['DECISION_BATCH']),) if os.environ.get('DECISION_BATCH') else (8,16,32)
    for batch in batches:
        assert batch in (1,2,4,8,16,32)
        destination=ROOT/f'throughput-{batch}';destination.mkdir()
        model,processor=load(path)
        try:
            if prepared is None:prepared=prepare(model,processor,records)
            assert len(prepared[0])==384
            warmup=destination/'warmup';warmup.mkdir()
            train(model,processor,records,warmup,6,batch,benchmark=True,prepared=prepared)
            timing=train(model,processor,records,destination,6,batch,benchmark=True,prepared=prepared,discard_steps=0)
            trials.append(timing)
        except torch.OutOfMemoryError:
            (destination/'oom.json').write_text(json.dumps({'batch':batch,'status':'OOM'}))
            break
        finally:
            del model,processor;gc.collect();torch.cuda.empty_cache()
    assert trials,'No microbatch fits GPU'
    best=max(trials,key=lambda t:t['steady_records_per_second'])
    (ROOT/'throughput.json').write_text(json.dumps({'trials':trials,'selected':best,
        'policy':'same 384 records and effective batch 64; six warmup steps followed by a timed complete six-step epoch; discard timing updates and reload baseline before actual training'},indent=2))
    return best['batch']


def text_eval(model,processor,records,destination,stage):
    items,report=DecisionModel.build_dataset(records,processor,model)
    assert not report['skipped'] and not report['truncated'],report
    logits,flat=collect_logits(model,processor,items,stage)
    return score(model,logits,flat,records,destination,stage)


def evaluate(model,processor,name,visual,text,manifest,final=False):
    destination=ROOT/name;destination.mkdir(exist_ok=True)
    game_eval.DATA=DATA;game_eval.OUT=destination
    metrics={'text':text_eval(model,processor,text,destination,'text')}
    metrics['vision']=game_eval.evaluate(model,processor,visual,'vision')
    game_manifest={'rollout_seeds':manifest['test_seeds'] if final else manifest['dev_seeds'],
                   'max_pieces':manifest['test_max_pieces'] if final else manifest['dev_max_pieces']}
    metrics['games']=game_eval.play(model,processor,game_manifest,'model')
    (destination/'metrics.json').write_text(json.dumps(metrics,indent=2));return metrics


def collect_failures(model,processor,manifest,excluded):
    result=[];seen=set(excluded)
    for seed in manifest['dagger_seeds']:
        rng=random.Random(seed);board=[[0]*WIDTH for _ in range(HEIGHT)]
        for step in range(40):
            piece=rng.choice(list(SHAPES));best=teacher(board,piece)
            if value(board,piece,best)<-1e5:break
            key=board_key(board)
            if key not in seen:
                seen.add(key)
                row=record(board,piece,f'failure-{len(result):05d}',seed*100+step,DATA,auxiliary=len(result)%2==0)
                row['episode']=seed;result.append(row)
            q,mapping=question(piece,seed*100+step)
            pred=game_eval.predict(model,processor,q,render(board,piece))
            board,_,dead=drop(board,piece,mapping[pred['answer']])
            if dead:break
        print('FAILURE_COLLECTION',seed,len(result),flush=True)
    (ROOT/'failure-train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result))
    assert result,'No usable on-policy states'
    return result


def main():
    set_seed(3407);resume=os.environ.get('DECISION_RESUME_BASELINE')=='1'
    ROOT.mkdir(exist_ok=resume)
    if resume:
        assert (ROOT/'baseline/metrics.json').exists() and not (ROOT/'expanded/adapter').exists(), 'Only baseline-only recovery is supported'
    manifest=json.loads((DATA/'data-manifest.json').read_text())
    for split,digest in manifest['sha256'].items():assert hashlib.sha256((DATA/f'{split}.jsonl').read_bytes()).hexdigest()==digest
    for path,digest in manifest['image_sha256'].items():assert hashlib.sha256((DATA/path).read_bytes()).hexdigest()==digest
    manifest.update(student_base='unsloth/Qwen3.5-4B',student_revision='3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636',
        original_adapter='/content/student-4b-adapter',recipe='mixed text SOTA soft targets + simulator visual consequences; then on-policy state aggregation',
        selection='equal mean of text task-mean accuracy, vision teacher-tie accuracy, and dev mean lines / dev teacher mean lines (capped 1)',
        retention='keep >=80% baseline dev lines; vision accuracy >= baseline minus .05; text task mean >= baseline minus .03',
        budget='one G4, 90 minutes; 4B student, throughput trials, 150+150 steps',steps_per_stage=150,effective_batch=64,learning_rate=1e-4,teacher_metadata=json.loads(Path('/content/teacher-distillation/manifest.json').read_text()))
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    visual={s:rows(DATA,s) for s in ('train','dev','test')};text={s:rows(TEXT,s) for s in ('train','dev','test')}
    teacher_rows={r['id']:r for r in rows(Path('/content/teacher-distillation'),'train-targets')}
    train_text=[teacher_rows.get(r['id'],r) for r in text['train']]
    game_eval.OUT=ROOT;teacher_dev=game_eval.play(None,None,{'rollout_seeds':manifest['dev_seeds'],'max_pieces':manifest['dev_max_pieces']},'teacher')
    results={};paths={'baseline':Path('/content/student-4b-adapter')}
    for name in ('baseline',):
        if resume:results[name]=json.loads((ROOT/name/'metrics.json').read_text())
        else:
            model,processor=load(paths[name]);results[name]=evaluate(model,processor,name,visual['dev'],text['dev'],manifest)
            del model,processor;gc.collect();torch.cuda.empty_cache()
    baseline=results['baseline']
    def select():
        valid=[]
        for name,m in results.items():
            m['selection_score']=(m['text']['task_mean_accuracy']+m['vision']['teacher_tie_accuracy']+min(1,m['games']['mean_lines']/max(teacher_dev['mean_lines'],1)))/3
            m['eligible']=m['text']['task_mean_accuracy']>=baseline['text']['task_mean_accuracy']-.03 and m['games']['mean_lines']>=.8*baseline['games']['mean_lines'] and m['vision']['teacher_tie_accuracy']>=baseline['vision']['teacher_tie_accuracy']-.05
            if m['eligible']:valid.append(name)
        (ROOT/'development.json').write_text(json.dumps(results,indent=2))
        return max(valid,key=lambda k:results[k]['selection_score'])
    best=select()
    dest=ROOT/'expanded';dest.mkdir(exist_ok=resume);rng=random.Random(3407)
    expanded=train_text+rng.sample(visual['train'],len(train_text));rng.shuffle(expanded)
    batch=tune(paths[best],expanded)
    steps=int(os.environ.get('DECISION_STEPS','150'))
    assert steps>=20, 'Use at least 20 steps per stage'
    deadline=os.environ.get('DECISION_DEADLINE_UNIX')
    if deadline:
        timing=json.loads((ROOT/'throughput.json').read_text())['selected']
        seconds_per_step=64/timing['steady_records_per_second']
        steps=min(steps,int((float(deadline)-time.time()-900)/(2*seconds_per_step*1.2)))
        assert steps>=20, 'Insufficient time for a meaningful bounded run and evaluation'
        manifest['time_budget']={'deadline_unix':float(deadline),'evaluation_and_recovery_reserve_seconds':900,'training_time_margin':1.2}
    manifest['steps_per_stage']=steps
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('TRAINING_RECIPE',steps,batch,flush=True)
    model,processor=load(paths[best])
    train(model,processor,expanded,dest,steps,batch);paths['expanded']=dest/'adapter'
    results['expanded']=evaluate(model,processor,'expanded',visual['dev'],text['dev'],manifest)
    del model,processor;gc.collect();torch.cuda.empty_cache()
    best=select();model,processor=load(paths[best])
    excluded={r['board_key'] for split in ('dev','test') for r in visual[split]}
    for split in ('dev','test'):excluded.update(r['board_key'] for r in rows(Path('/content/tetris-data'),split))
    failures=collect_failures(model,processor,manifest,excluded)
    failure_train=train_text+rng.sample(visual['train'],len(train_text)//2)+rng.choices(failures,k=len(train_text)//2);rng.shuffle(failure_train)
    dest=ROOT/'failure';dest.mkdir();train(model,processor,failure_train,dest,steps,batch);paths['failure']=dest/'adapter'
    results['failure']=evaluate(model,processor,'failure',visual['dev'],text['dev'],manifest)
    del model,processor;gc.collect();torch.cuda.empty_cache()
    best=select()
    (ROOT/'selection.json').write_text(json.dumps({'selected':best,'adapter':str(paths[best]),'development':results[best],
        'test_status':'selection frozen before final inference','teacher_dev':teacher_dev},indent=2))
    final={}
    for name in dict.fromkeys(('baseline',best)):
        model,processor=load(paths[name]);final[name]=evaluate(model,processor,'final-'+name,visual['test'],text['test'],manifest,final=True)
        if name==best:
            final[name]['vision_blank']=game_eval.evaluate(model,processor,visual['test'],'vision-blank',blank=True)
            row=visual['test'][0];prediction=game_eval.predict(model,processor,row['questions'],Image.open(DATA/row['image']).convert('RGB'))
            text_row=text['test'][0];q=text_row['questions'];q=json.loads(q) if isinstance(q,str) else q
            text_prediction=DecisionModel.predict(model,processor,text_row['state'],q)
            (ROOT/'reload-probe.json').write_text(json.dumps({'row':row,'prediction':prediction,'text_row':text_row,'text_prediction':text_prediction},indent=2))
        del model,processor;gc.collect();torch.cuda.empty_cache()
    game_eval.OUT=ROOT
    final['teacher_games']=game_eval.play(None,None,{'rollout_seeds':manifest['test_seeds'],'max_pieces':manifest['test_max_pieces']},'teacher')
    (ROOT/'final.json').write_text(json.dumps(final,indent=2))
    shutil.copytree(paths[best],ROOT/'adapter')
    print('MULTITASK_OK',best,json.dumps(final),flush=True)


if __name__=='__main__':main()
