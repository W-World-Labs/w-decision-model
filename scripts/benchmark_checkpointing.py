"""Compare checkpointing off on the exact previously timed training records.

Run after the model experiment, with no other GPU process. Discard probe weights;
this report is a performance recommendation and does not change model selection.
"""
import json
import os
import random
from pathlib import Path
from train_multitask import ROOT,DATA,TEXT,rows,load,prepare,train,torch,DecisionTrainer,TrainingArguments


def main():
    prior=json.loads((ROOT/'throughput.json').read_text());reference_batch=prior['selected']['batch']
    batch=int(os.environ.get('DECISION_PROBE_BATCH',reference_batch))
    assert batch in (1,2,4,8,16,32) and 64%batch==0
    assert 'same 384 records' in prior['policy']
    stress=os.environ.get('DECISION_STRESS_FULL')=='1'
    destination=ROOT/f'throughput-{batch}-no-checkpoint';destination.mkdir(exist_ok=stress)
    distilled={r['id']:r for r in rows(Path('/content/teacher-distillation'),'train-targets')}
    text=[distilled.get(r['id'],r) for r in rows(TEXT,'train')]
    rng=random.Random(3407);expanded=text+rng.sample(rows(DATA,'train'),len(text));rng.shuffle(expanded)
    rng=random.Random(913)
    records=rng.sample([r for r in expanded if 'image' in r],192)+rng.sample([r for r in expanded if 'image' not in r],192);rng.shuffle(records)
    previous=json.loads((ROOT/f'throughput-{reference_batch}'/'training.json').read_text())
    assert [r['id'] for r in records]==previous['train_ids']
    model,processor=load('/content/student-4b-adapter')
    assert model.encoder.is_gradient_checkpointing, 'Baseline was not using checkpointing; no off comparison is valid'
    model.encoder.gradient_checkpointing_disable()
    assert not model.encoder.is_gradient_checkpointing
    if stress:
        items,report=prepare(model,processor,expanded)
        worst=sorted(items,key=lambda r:len(r['input_ids']),reverse=True)[:batch]
        torch.cuda.reset_peak_memory_stats()
        result={'batch':batch,'full_records':len(items),'longest_sequence_lengths':[len(r['input_ids']) for r in worst],'checkpointing':False}
        try:
            trainer=DecisionTrainer(model=model,processing_class=processor,train_dataset=worst,args=TrainingArguments(
                output_dir=str(destination/'stress'),per_device_train_batch_size=batch,gradient_accumulation_steps=1,
                max_steps=1,bf16=True,learning_rate=1e-4,save_strategy='no',report_to='none',seed=3407))
            trainer.train();result.update(status='passed',peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        except torch.OutOfMemoryError as error:result.update(status='oom',error=str(error))
        (destination/'full-recipe-stress.json').write_text(json.dumps(result,indent=2))
        comparison=json.loads((ROOT/'checkpointing-comparison.json').read_text());comparison['full_recipe_stress']=result
        comparison['recommendation']='retain checkpointing for the full recipe; longest batch does not fit' if result['status']=='oom' else 'no-checkpoint candidate passed longest-batch memory test; quality run still used checkpointing'
        (ROOT/'checkpointing-comparison.json').write_text(json.dumps(comparison,indent=2))
        print('CHECKPOINT_STRESS',result['status'],flush=True);return
    prepared=prepare(model,processor,records)
    warmup=destination/'warmup';warmup.mkdir()
    train(model,processor,records,warmup,6,batch,benchmark=True,prepared=prepared)
    timing=train(model,processor,records,destination,6,batch,benchmark=True,prepared=prepared,discard_steps=0)
    assert not model.encoder.is_gradient_checkpointing
    current=json.loads((destination/'training.json').read_text())
    ratio=current['metrics']['train_samples_per_second']/previous['metrics']['train_samples_per_second']
    (ROOT/'checkpointing-comparison.json').write_text(json.dumps({'status':'completed','batch':batch,'reference_checkpointing_on_batch':reference_batch,'same_records':384,
        'checkpointing_on_records_per_second':previous['metrics']['train_samples_per_second'],
        'checkpointing_off_records_per_second':current['metrics']['train_samples_per_second'],
        'speed_ratio':ratio,'checkpointing_off_peak_reserved_gib':timing['peak_reserved_gib'],
        'recommendation':'disable checkpointing for this fitting microbatch' if ratio>1.03 else 'keep existing configuration; no material speedup observed',
        'scope':'sequential warm trials on one fixed sample; probe weights discarded; selected model remains unchanged'},indent=2))
    print('CHECKPOINT_BENCHMARK_OK',ratio,flush=True)


if __name__=='__main__':
    try:main()
    except torch.OutOfMemoryError as error:
        batch=int(os.environ.get('DECISION_PROBE_BATCH',json.loads((ROOT/'throughput.json').read_text())['selected']['batch']))
        result={'status':'oom','batch':batch,'checkpointing':False,'error':str(error),'recommendation':'this configuration does not fit; retain the selected trained model'}
        (ROOT/f'throughput-{batch}-no-checkpoint'/'oom.json').write_text(json.dumps(result,indent=2))
        (ROOT/'checkpointing-comparison.json').write_text(json.dumps(result,indent=2))
        print('CHECKPOINT_BENCHMARK_OOM',batch,flush=True)
