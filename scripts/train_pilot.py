"""One bounded multi-domain pilot, with fixed pre/post diagnostics."""
import os
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT','30')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT','60')
import hashlib
import json
from pathlib import Path
import subprocess
import time
from mind_decision import DecisionModel, DecisionTrainer, is_bfloat16_supported
from mind_decision import decision_logits, served_temperatures, decision_metrics
import torch
from huggingface_hub import HfApi
from transformers import TrainingArguments, TrainerCallback, set_seed


def collect_logits(model, tokenizer, items, stage):
    logits, flat = [], []
    started = time.monotonic()
    for start in range(0, len(items), 64):
        z, rows = decision_logits(model, tokenizer, items[start:start+64], batch_size=2)
        logits.extend(z)
        flat.extend({**row,'row':row['row']+start} for row in rows)
        print(f'{stage}: {min(start+64,len(items))}/{len(items)} records, {time.monotonic()-started:.1f}s', flush=True)
    return logits, flat


def score(model, logits, items, records, out, stage):
    temperatures = served_temperatures(model.decision_config,logits,items)
    result = {}
    with (out/f'{stage}-predictions.jsonl').open('w') as f:
        for z,item,t in zip(logits,items,temperatures):
            p=(z/t).softmax(-1).tolist()
            f.write(json.dumps({'id':records[item['row']]['id'],'task':records[item['row']]['task'],
                 'type':item['qtype'],'label':item['label'],'target':item['target'],'probabilities':p})+'\n')
    for task in sorted({r['task'] for r in records}):
        ix=[i for i,x in enumerate(items) if records[x['row']]['task']==task]
        zs=[logits[i] for i in ix]; its=[items[i] for i in ix]; ts=[temperatures[i] for i in ix]
        m=decision_metrics(zs,its,ts)
        ps=[(z/t).softmax(-1) for z,t in zip(zs,ts)]
        m['brier_soft']=sum(float(((p-torch.tensor(x['target']))**2).sum()) for p,x in zip(ps,its))/len(its)
        m['hard_label_nll']=sum(float(-p[x['label']].clamp_min(1e-12).log()) for p,x in zip(ps,its))/len(its)
        m['decisions']=len(its)
        # This diagnostic F1 uses the labels observed in gold or predictions,
        # and is not the official full-dataset DI macro-F1.
        if task!='typed':
            pairs=[(x['label'],int(p.argmax())) for p,x in zip(ps,its)]
            labels=set(a for a,b in pairs)|set(b for a,b in pairs)
            f1=[]
            for label in labels:
                tp=sum(a==label and b==label for a,b in pairs)
                denom=sum(a==label for a,b in pairs)+sum(b==label for a,b in pairs)
                f1.append(2*tp/denom)
            m['macro_f1_observed_labels']=sum(f1)/len(f1)
        result[task]=m
    result['task_mean_accuracy']=sum(result[t]['accuracy'] for t in result)/len(result)
    return result


def main():
    seed=3407; set_seed(seed)
    out=Path(os.environ.get('DECISION_OUTPUT','/content/small-pilot-run'))
    out.mkdir(parents=True,exist_ok=False)
    data=Path(os.environ.get('DECISION_DATA','/content/pilot-data'))
    manifest=json.loads((data/'data-manifest.json').read_text())
    records={}
    for split in ['train','dev','calibration','test']:
        path=data/f'{split}.jsonl'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['sha256'][split]
        records[split]=[json.loads(line) for line in path.read_text().splitlines()]
    base=os.environ.get('DECISION_BASE','unsloth/Qwen3.5-0.8B')
    revision=os.environ.get('DECISION_REVISION') or HfApi().model_info(base).sha
    model,tokenizer=DecisionModel.from_pretrained(model_name=base,revision=revision,max_seq_length=4096,load_in_4bit=True)
    model=DecisionModel.get_peft_model(model,r=32,lora_alpha=32,lora_dropout=0,use_gradient_checkpointing=True,random_state=seed)
    items={};reports={}
    for split,rows in records.items():
        items[split],reports[split]=DecisionModel.build_dataset(rows,tokenizer,model)
        assert items[split] and not reports[split]['skipped'] and not reports[split]['truncated'],(split,reports[split])
    steps=int(os.environ.get('DECISION_STEPS','200'))
    batch=int(os.environ.get('DECISION_BATCH','2'))
    accumulation=int(os.environ.get('DECISION_ACCUMULATION','8'))
    manifest.update(base_model=base,base_revision=revision,seed=seed,steps=steps,lora_rank=32,lora_alpha=32,
        learning_rate=2e-4,max_seq_length=4096,effective_batch=batch*accumulation,
        batch=batch,accumulation=accumulation,gpu=torch.cuda.get_device_name(0),reports=reports)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'environment.txt').write_bytes(subprocess.check_output(['uv','pip','freeze','--python',os.sys.executable]))
    metrics={}
    def persist():
        (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
        print(json.dumps(metrics),flush=True)
    started=time.monotonic()
    logits,flat=collect_logits(model,tokenizer,items['test'],'baseline')
    metrics['before']=score(model,logits,flat,records['test'],out,'before')
    metrics['baseline_seconds']=time.monotonic()-started;persist()
    class RecoveryCheckpoint(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == 100:
                model.save_pretrained(str(out/'adapter-step-100'))
                print('Saved step-100 weights (not optimizer/resume state)',flush=True)
    trainer=DecisionTrainer(model=model,processing_class=tokenizer,train_dataset=items['train'],
        callbacks=[RecoveryCheckpoint()],
        args=TrainingArguments(output_dir=str(out/'checkpoints'),per_device_train_batch_size=batch,
             gradient_accumulation_steps=accumulation,max_steps=steps,warmup_steps=10,learning_rate=2e-4,
             lr_scheduler_type='cosine',weight_decay=0.01,bf16=is_bfloat16_supported(),
             fp16=False,logging_steps=10,save_strategy='no',report_to='none',seed=seed))
    metrics['training']=trainer.train().metrics;persist()
    # Save an uncalibrated recovery artifact before evaluation/calibration.
    model.save_pretrained(str(out/'adapter-uncalibrated'))
    metrics['dev_uncalibrated']=DecisionModel.evaluate(model,tokenizer,items['dev'],batch_size=2)
    started=time.monotonic()
    logits,flat=collect_logits(model,tokenizer,items['test'],'post-training')
    metrics['after_uncalibrated']=score(model,logits,flat,records['test'],out,'after_uncalibrated')
    metrics['post_eval_seconds']=time.monotonic()-started;persist()
    metrics['calibration']=DecisionModel.calibrate(model,tokenizer,items['calibration'],batch_size=2)
    metrics['after_calibrated']=score(model,logits,flat,records['test'],out,'after_calibrated')
    metrics['peak_gpu_reserved_gib']=torch.cuda.max_memory_reserved()/1024**3
    model.save_pretrained(str(out/'adapter'))
    DecisionModel.for_inference(model)
    probe={'state':'I was charged twice. Please refund the duplicate payment.',
        'questions':{'refund':{'type':'noul','instructions':'Does the customer request a refund?'}}}
    if os.environ.get('DECISION_PROBE_FROM_DATA')=='1':
        probe={k:records['test'][0][k] for k in ('state','questions')}
    (out/'probe.json').write_text(json.dumps(probe,indent=2))
    demo=DecisionModel.predict(model,tokenizer,probe['state'],probe['questions'])
    (out/'prediction.json').write_text(json.dumps(demo,indent=2))
    persist();print('PILOT_OK',flush=True)


if __name__=='__main__':main()
