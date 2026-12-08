"""Bounded Mind feasibility run: original LM baseline, joint training and reload.

Uses the MIT Transformers/PEFT adapter and original Apache-2.0 Clef head.
Synthetic scores do not establish MyWorld extraction quality. No Colab calls.
"""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import argparse
from collections import Counter
import ast
import gc
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import shutil
import time
from types import SimpleNamespace

from mind_models import MODEL_PROFILES,add_model_arguments,model_base,require_training_support,tokenizer_directory,verify_model_config


def parse_args():
    p=argparse.ArgumentParser()
    add_model_arguments(p)
    p.add_argument('--source-manifest',type=Path,required=True)
    p.add_argument('--source-description',type=Path,help='Original source URLs/revisions, if recorded separately.')
    p.add_argument('--baseline-run',type=Path,help='Reuse complete, matching original baselines after an engineering-only training fix.')
    p.add_argument('--probe-only',action='store_true',help='At most two optimizer steps; gradients/metrics only, no quality evaluation or adapter release.')
    p.add_argument('--gradient-checkpointing',action='store_true',help='Recompute backbone activations for larger BF16 capacity comparisons.')
    p.add_argument('--load-in-4bit',action='store_true',help='Quantize the verified original checkpoint at load time; required for the T4 pilot.')
    p.add_argument('--resume-checkpoint',type=Path,help='Verified complete checkpoint; retain the original total steps and use a new output directory.')
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1);p.add_argument('--batch',type=int,default=4)
    p.add_argument('--accumulation',type=int,default=2);p.add_argument('--max-minutes',type=float,default=20)
    p.add_argument('--stage',choices=('full','baseline','candidate','accept'),default='full')
    p.add_argument('--candidate',type=Path,help='Completed frozen candidate; reuse its weights for development or one test acceptance without training.')
    p.add_argument('--null-loss-weight',type=float,default=1.0)
    p.add_argument('--checkpoint-steps',type=int,default=40);p.add_argument('--max-gpu-temperature',type=int,default=80)
    p.add_argument('--local-weights-until-pass',action='store_true',default=True)
    args=p.parse_args()
    args.base=model_base(args.model_profile,args.base)
    return args


if __name__=='__main__':
    args=parse_args()
    require_training_support(args.model_profile)
    verify_model_config(args.model_profile,args.base)


from mind_decision import DecisionModel, DecisionTrainer
from mind_decision import DecisionCollator, decision_logits, no_cudnn_attention, amp_dtype, forced_float32
import torch
from safetensors.torch import load_file, save_file
from transformers import Trainer, TrainingArguments, TrainerCallback, set_seed
from mind_data import FIELDS, compact, load, sha, generation_prompt, decode_generation, score
from mind_pointer import SpanPointer, pointer_loss
from mind_paper import SCOPE_NAMES,scope_index,FRAMEWORK_SHA256
from mind_backup import copy_run_metadata


MAX_LENGTH = 1024
GENERATION_BUDGET = 192
LOCAL_WEIGHTS = False
GENERATION_EXAMPLES = None
GENERATE_GRAPH = None


def write(path, obj):
    temp=path.with_name(path.name+'.partial')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)


def text_backbone(model):
    base = model._backbone()
    body = getattr(base, 'model', None) or base.base_model
    return getattr(body, 'language_model', body)


def encode_source(tok, rows):
    enc = tok([r['state']['text'] for r in rows], padding=True, truncation=False,
              add_special_tokens=False, return_offsets_mapping=True, return_tensors='pt')
    offsets = enc.pop('offset_mapping')
    assert enc['input_ids'].shape[1] <= MAX_LENGTH, 'Source truncation is prohibited.'
    starts = torch.zeros((len(rows),len(FIELDS)),dtype=torch.long)
    ends = starts.clone(); present = torch.zeros_like(starts,dtype=torch.bool)
    supervised=torch.ones_like(present)
    for b, r in enumerate(rows):
        for f, field in enumerate(FIELDS):
            if field in r.get('auxiliary_unavailable_fields',[]):supervised[b,f]=False;continue
            gold = r['spans'][field]
            if gold is None:continue
            a,z = gold['start'],gold['end']
            first = [j for j,(x,y) in enumerate(offsets[b].tolist()) if x <= a < y]
            last = [j for j,(x,y) in enumerate(offsets[b].tolist()) if x < z <= y]
            assert first and last, ('Unalignable span',r['id'],field)
            i,j = first[0],last[-1]
            x,y = offsets[b,i,0].item(),offsets[b,j,1].item()
            assert r['state']['text'][x:y].strip() == gold['quote'], ('Span straddles non-whitespace token boundary',r['id'],field)
            starts[b,f],ends[b,f],present[b,f] = i,j,True
    return dict(enc), offsets, starts, ends, present,supervised


class MindCollator:
    def __init__(self, tok, processor, model):
        self.tok,self.processor,self.model = tok,processor,model
        self.training=False;self.visits=Counter();self.stage_samples=Counter()
        self.decision = DecisionCollator(tok.pad_token_id,tokenizer=processor,max_len=MAX_LENGTH,permute_fields=False)

    def __call__(self, rows):
        items,report = DecisionModel.build_dataset(rows,self.processor,self.model)
        assert len(items)==len(rows) and not report['skipped'] and not report['truncated'],report
        source,_,starts,ends,present,supervised = encode_source(self.tok,rows)
        sequences,labels = [],[]
        for row in rows:
            examples=GENERATION_EXAMPLES(row,self.tok) if GENERATION_EXAMPLES else [(generation_prompt(row,self.tok),row['target'])]
            visit=self.visits[row['id']]
            if self.training:self.visits[row['id']]+=1
            if self.training and GENERATION_EXAMPLES:
                selected=[examples[0]]
                self.stage_samples['entities']+=1
                if len(examples)>1:
                    index=1+visit%(len(examples)-1);selected.append(examples[index]);self.stage_samples['relation_batch_'+str(index)]+=1
                examples=selected
            for prompt,answer in examples:
                prefix = self.tok(prompt,add_special_tokens=False)['input_ids']
                target = self.tok(compact(answer)+self.tok.eos_token,add_special_tokens=False)['input_ids']
                assert len(prefix)+len(target)<=MAX_LENGTH
                sequences.append(prefix+target);labels.append([-100]*len(prefix)+target)
        width=max(map(len,sequences)); keep=max(sum(x!=-100 for x in y) for y in labels)+1
        generation=dict(input_ids=torch.tensor([[self.tok.pad_token_id]*(width-len(x))+x for x in sequences]),
                        attention_mask=torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in sequences]),
                        labels=torch.tensor([[-100]*(width-len(x))+x for x in labels])[:,-keep:],logits_to_keep=keep)
        # Pure text positions must not reuse multimodal rope_deltas cached by
        # an earlier generation batch with a different batch size.
        positions=(generation['attention_mask'].cumsum(-1)-1).clamp(min=0)
        generation['position_ids']=positions.unsqueeze(0).expand(3,-1,-1).contiguous()
        return dict(decision=self.decision(items),source=source,starts=starts,ends=ends,present=present,supervised=supervised,scope_ids=torch.tensor([scope_index(row) for row in rows]),generation=generation)


class MindTrainer(DecisionTrainer):
    def train(self,*args,**kwargs):
        return Trainer.train(self,*args,**kwargs)

    def _get_train_sampler(self,train_dataset=None):
        return Trainer._get_train_sampler(self,train_dataset)

    def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
        decision=super().compute_loss(model,inputs['decision'])
        with no_cudnn_attention():
            hidden=text_backbone(model)(**inputs['source'],use_cache=False,return_dict=True).last_hidden_state
            pointer=pointer_loss(model.pointer_head(hidden,inputs['source']['attention_mask'].bool(),inputs['starts'],inputs['scope_ids']),
                                 inputs['starts'],inputs['ends'],inputs['present'],null_weight=getattr(self,'null_loss_weight',1.0),supervised=inputs['supervised'])
            generation=model.encoder(**inputs['generation'],use_cache=False)
        loss=(decision+pointer+generation.loss)/3
        assert torch.isfinite(loss),'Non-finite Mind loss'
        self.latest_components=dict(decision=float(decision.detach()),pointer=float(pointer.detach()),generation=float(generation.loss.detach()))
        return (loss,{'loss':loss}) if return_outputs else loss

    def _save(self,output_dir=None,state_dict=None):
        super()._save(output_dir,state_dict)
        folder=Path(output_dir or self.args.output_dir)
        save_file({k:v.detach().cpu().contiguous() for k,v in self.model.pointer_head.state_dict().items()},str(folder/'mind_pointer.safetensors'))
        write(folder/'mind_pointer_config.json',dict(hidden_size=self.model.pointer_hidden_size,fields=list(FIELDS),width=128,scope_names=SCOPE_NAMES))

    def _load_from_checkpoint(self,resume_from_checkpoint,model=None):
        super()._load_from_checkpoint(resume_from_checkpoint,model)
        (model or self.model).pointer_head.load_state_dict(load_file(str(Path(resume_from_checkpoint)/'mind_pointer.safetensors')),strict=True)


def save_evaluation_progress(folder,predictions):
    partial=folder/'partial-predictions.jsonl'
    temp=folder/'partial-predictions.tmp'
    temp.write_text(''.join(compact(p)+'\n' for p in predictions));temp.replace(partial)


@torch.no_grad()
def evaluate(model,processor,rows,folder,mode,batch=8):
    folder.mkdir(parents=True,exist_ok=False)
    tok=getattr(processor,'tokenizer',processor);device=next(model.parameters()).device
    model.eval();predictions=[];durations=[];caps=0
    torch.cuda.reset_peak_memory_stats()
    for begin in range(0,len(rows),batch):
        part=rows[begin:begin+batch]
        torch.cuda.synchronize();start=time.perf_counter()
        if mode=='generation' and GENERATE_GRAPH:
            assert batch==1
            prediction=GENERATE_GRAPH(model,tok,part[0],GENERATION_BUDGET)
            predictions.append(prediction);caps+=prediction['hit_token_limit']
        elif mode=='generation':
            tok.padding_side='left'
            enc=tok([generation_prompt(r,tok) for r in part],return_tensors='pt',padding=True,add_special_tokens=False).to(device)
            with no_cudnn_attention(),torch.autocast('cuda',dtype=amp_dtype(model,device) or torch.float32,enabled=not forced_float32(model)):
                generated=model.encoder.generate(**enc,max_new_tokens=GENERATION_BUDGET,do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id)
            tokens=generated[:,enc['input_ids'].shape[1]:]
            decoded=tok.batch_decode(tokens,skip_special_tokens=True)
            eos=model.encoder.generation_config.eos_token_id
            eos=set(eos if isinstance(eos,list) else [eos])
            for r,text,ids in zip(part,decoded,tokens.tolist()):
                capped=len(ids)==GENERATION_BUDGET and not any(x in eos for x in ids)
                caps+=capped
                predictions.append(dict(id=r['id'],prediction=decode_generation(text,r),raw_output=text,hit_token_limit=capped))
        else:
            tok.padding_side='right'
            enc,offsets,_,_,_,_=encode_source(tok,part)
            enc={k:v.to(device) for k,v in enc.items()}
            with no_cudnn_attention(),torch.autocast('cuda',dtype=amp_dtype(model,device) or torch.float32,enabled=not forced_float32(model)):
                hidden=text_backbone(model)(**enc,use_cache=False,return_dict=True).last_hidden_state
                first,last,null=model.pointer_head(hidden,enc['attention_mask'].bool(),scope_ids=torch.tensor([scope_index(row) for row in part],device=device))
            items,report=DecisionModel.build_dataset(part,processor,model)
            assert not report['skipped'] and not report['truncated'],report
            logits,flat=decision_logits(model,processor,items,batch_size=batch)
            assert len(logits)==len(part)
            # Three fixed status choices; preserve raw logits for calibration.
            from clef_schema import question_options
            option_ids=[x[0] for x in question_options(part[0]['questions']['status'])]
            for b,r in enumerate(part):
                spans={}
                for f,field in enumerate(FIELDS):
                    if null[b,f].sigmoid().item()>=.5:
                        spans[field]=None;continue
                    i,j=first[b,f].argmax().item(),last[b,f].argmax().item()
                    a,z=offsets[b,i,0].item(),offsets[b,j,1].item()
                    raw=r['state']['text'][a:z];trimmed=raw.strip()
                    a+=len(raw)-len(raw.lstrip());z=a+len(trimmed)
                    spans[field]=dict(start=a,end=z,quote=trimmed)
                values=logits[b].float().tolist()
                status=option_ids[max(range(len(values)),key=values.__getitem__)]
                predictions.append(dict(id=r['id'],prediction=dict(status=status,spans=spans),status_option_ids=option_ids,status_logits=values,
                                        null_probabilities=null[b].sigmoid().tolist()))
        torch.cuda.synchronize();durations.append(time.perf_counter()-start)
        save_evaluation_progress(folder,predictions)
        print('MIND_EVAL',folder.name,begin+len(part),len(rows),flush=True)
    tok.padding_side='right'
    (folder/'predictions.jsonl').write_text(''.join(compact(p)+'\n' for p in predictions))
    result=score(rows,predictions)
    if mode=='generation' and GENERATE_GRAPH:
        for key in ('json_schema_valid','referential_valid','grounding_valid'):
            result['normalized_'+key+'_rate']=sum(p['normalized_validation'][key] for p in predictions)/max(1,len(predictions))
        result['normalization_scope']='Primary F1 and invalid/duplicate penalties score raw graph claims. Normalized JSON compliance is a separate executor diagnostic.'
    cohorts=sorted({r['evaluation_cohort'] for r in rows if r.get('evaluation_cohort')})
    if cohorts:
        result['by_cohort']={name:score([r for r in rows if r.get('evaluation_cohort')==name],[p for p in predictions if p['id'] in {r['id'] for r in rows if r.get('evaluation_cohort')==name}]) for name in cohorts}
    modules=sorted({r.get('task_scope','') for r in rows if r.get('task_scope','').startswith('paper:')})
    if modules:result['by_module']={name:score([r for r in rows if r.get('task_scope')==name],[p for p in predictions if p['id'] in {r['id'] for r in rows if r.get('task_scope')==name}]) for name in modules}
    if mode=='generation' and GENERATE_GRAPH:result['citation_failures']=sum(p.get('citation_failures',0) for p in predictions)
    result.update(mode=mode,batch=batch,batch_seconds=durations,wall_seconds=sum(durations),records_per_second=len(rows)/sum(durations),
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,hit_token_limit=caps,
                  timing_scope='End-to-end task batch, including tokenization, generation or pointer+decision forwards, and decoding; cold batch included.')
    write(folder/'metrics.json',result)
    return result,predictions


def save_record(folder,output):
    relative=folder.relative_to(output)
    if str(relative)=='.' or relative.parts[0] in ('adapter','checkpoints'):return
    write(folder/'snapshot.json',dict(storage_policy='local_only',files={str(p.relative_to(folder)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='snapshot.json'}))


def finish_metadata(args):
    folder=copy_run_metadata(args.output,args.output/'run-metadata')
    write(folder/'weight-retention.json',dict(policy='local_only_no_uploads',weights_uploaded=False))
    save_record(folder,args.output)


def evaluation_ast(path):
    node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='evaluate')
    # Durable local output is outside the timed model/scoring path.
    for block in ast.walk(node):
        if hasattr(block,'body') and isinstance(block.body,list):
            block.body=[n for n in block.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='save_evaluation_progress')]
    return ast.dump(node)


def main(args):
    global MAX_LENGTH, GENERATION_BUDGET, generation_prompt, decode_generation, score, LOCAL_WEIGHTS, FIELDS, GENERATION_EXAMPLES, GENERATE_GRAPH
    LOCAL_WEIGHTS=args.local_weights_until_pass
    assert 1<=args.null_loss_weight<=4
    assert 1<=args.checkpoint_steps<=120 and 60<=args.max_gpu_temperature<=80
    assert args.stage!='accept' or args.candidate
    assert not args.candidate or args.stage in ('candidate','accept')
    assert args.stage not in ('candidate','accept') or args.baseline_run
    assert not args.resume_checkpoint or (not args.candidate and not args.probe_only and args.stage in ('full','candidate') and args.baseline_run), 'Resume needs the matching original baseline run.'
    assert torch.cuda.is_available(), 'Mind requires an authorized CUDA GPU.'
    native_bf16=torch.cuda.is_bf16_supported(including_emulation=False)
    assert native_bf16 or (args.load_in_4bit and args.gradient_checkpointing), 'T4 requires explicit 4-bit loading and gradient checkpointing.'
    backbone_dtype=torch.bfloat16 if native_bf16 else torch.float32

    assert 1<=args.steps<=120 and 0<args.max_minutes<=60,'This is a bounded feasibility pilot.'
    assert not args.probe_only or args.steps<=2
    set_seed(3407);os.umask(0o077)
    args.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((args.data/'data-manifest.json').read_text())
    if 'model_profile' in manifest:
        assert manifest['model_profile']==args.model_profile,'Dataset model profile changed; rebuild tokenizer-dependent admission.'
        assert manifest['tokenizer_sha256']==sha(tokenizer_directory(args.base)/'tokenizer.json'),'Dataset tokenizer changed; rebuild admission.'
    if 'student_admission' in manifest:
        assert manifest['student_admission']['tokenizer_sha256']==sha(tokenizer_directory(args.base)/'tokenizer.json'),'Student admission tokenizer changed; rebuild admission.'
    adapter='mind_data'
    if manifest['protocol_id']=='mind-myworld-primary-event-v1':
        adapter='mind_myworld'
        MAX_LENGTH=manifest['max_seq_length'];GENERATION_BUDGET=manifest['generation_max_new_tokens']
        assert manifest['label_tier']=='model-reviewed-silver' and manifest['privacy']=='private'
    elif manifest['protocol_id'] in ('mind-knowledge-graph-v5',):
        adapter='mind_graph'
        MAX_LENGTH=manifest['max_seq_length'];GENERATION_BUDGET=manifest['generation_max_new_tokens']
        assert manifest['label_tier'] in ('upstream_reference','model-reviewed-silver','mixed_reference_and_silver') and manifest['privacy']=='private'
    else:
        assert manifest['protocol_id']=='mind-pointer-feasibility-v1'
    task=importlib.import_module(adapter)
    if adapter in ('mind_myworld','mind_graph'):
        assert (manifest.get('guideline_version'),manifest.get('guideline_sha256'))==(task.GUIDELINE_VERSION,task.GUIDELINE_SHA256), 'Dataset and prompt policy differ; use the matching frozen run source or newly reviewed labels.'
    generation_prompt,decode_generation,score=task.generation_prompt,task.decode_generation,task.score
    if manifest['protocol_id']=='mind-knowledge-graph-v5':
        assert manifest['decoding_policy']=='indexed_heads_lmfe_v2'
        GENERATION_EXAMPLES,GENERATE_GRAPH=task.generation_examples,task.generate_graph
    FIELDS=task.FIELDS
    evaluation_batch=manifest.get('evaluation_batch',8)
    for split,digest in manifest['sha256'].items():assert sha(args.data/f'{split}.jsonl')==digest
    source=json.loads(args.source_manifest.read_text())
    verified=[]
    for f in source:
        path=Path(args.base)/f['path']
        assert path.stat().st_size==f['size'] and sha(path)==f['sha256'],('Source checkpoint changed',f['path'])
        verified.append(f)
    identity=dict(model='Mind',model_profile=args.model_profile,base_model_id=MODEL_PROFILES[args.model_profile]['model_id'],source_base=str(args.base),source_files=verified,data=manifest,seed=3407,
                  recipe=dict(steps=args.steps,batch=args.batch,accumulation=args.accumulation,lora_rank=16,learning_rate=2e-4,
                              loss_weights=dict(decision=1/3,pointer=1/3,generation=1/3),base_precision='NF4' if args.load_in_4bit else 'BF16',pointer_precision='FP32',max_seq_length=MAX_LENGTH,
                              task_adapter=adapter,generation_max_new_tokens=GENERATION_BUDGET,evaluation_batch=evaluation_batch),
                  code_sha256={f:sha(Path(__file__).with_name(f)) for f in ('train_mind.py','mind_decision.py','clef_schema.py','mind_models.py','mind_data.py','mind_myworld.py','mind_graph.py','mind_json.py','mind_paper.py','mind_pointer.py')},
                  gpu=torch.cuda.get_device_name(0),limitations=manifest['limitations'])
    identity['recipe'].update(gradient_checkpointing=args.gradient_checkpointing,null_loss_weight=args.null_loss_weight,stage=args.stage,local_weights_until_pass=LOCAL_WEIGHTS)
    identity['recipe'].update(load_in_4bit=args.load_in_4bit,activation_precision='BF16' if native_bf16 else 'FP32',weight_load_dtype=str(backbone_dtype))
    identity['recipe'].update(checkpoint_steps=args.checkpoint_steps,max_gpu_temperature_c=args.max_gpu_temperature)
    identity['framework_sha256']=FRAMEWORK_SHA256;identity['recipe']['pointer_scope_names']=list(SCOPE_NAMES)
    restored=None
    if args.resume_checkpoint:
        checkpoint=args.resume_checkpoint.resolve()
        inventory=json.loads((checkpoint/'checkpoint-manifest.json').read_text())
        actual={str(p.relative_to(checkpoint)) for p in checkpoint.rglob('*') if p.is_file() and p.name!='checkpoint-manifest.json'}
        assert actual==set(inventory), 'Incomplete or modified checkpoint file set.'
        for name,record in inventory.items():
            path=checkpoint/name
            assert not path.is_symlink() and path.resolve().is_relative_to(checkpoint), 'Unsafe checkpoint path.'
            assert path.stat().st_size==record['bytes'] and sha(path)==record['sha256'], ('Checkpoint integrity failure',name)
        assert {'optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json','mind-training-state.json','mind_pointer.safetensors'}<=actual
        restored=json.loads((checkpoint/'mind-training-state.json').read_text())
        for key in ('model_profile','base_model_id','source_files','data','seed','recipe','code_sha256','gpu','framework_sha256'):
            assert restored['identity'][key]==identity[key], ('Resume identity changed',key)
        trainer_state=json.loads((checkpoint/'trainer_state.json').read_text())
        assert 0<trainer_state['global_step']<args.steps and trainer_state['global_step']==restored['step']
        identity['resume']=dict(checkpoint=str(checkpoint),manifest_sha256=sha(checkpoint/'checkpoint-manifest.json'),step=restored['step'])
    if GENERATE_GRAPH:
        decoder=Path(os.environ['MIND_DECODE_DEPS']);assert decoder.name=='lmfe-817f944'
        identity['decoder']=dict(policy=manifest['decoding_policy'],upstream='https://github.com/noamgat/lm-format-enforcer',commit='817f944fcc8851917c40300a47f62d1defc3ffc3',
            files={str(p.relative_to(decoder)):sha(p) for p in sorted(decoder.rglob('*')) if p.is_file() and '__pycache__' not in str(p)})
    write(args.output/'run-identity.json',identity)
    shutil.copytree(args.data,args.output/'data')
    source_dir=args.output/'source';source_dir.mkdir()
    for name in ('train_mind.py','mind_decision.py','clef_schema.py','mind_models.py','mind_data.py','mind_myworld.py','mind_graph.py','mind_json.py','mind_paper.py','mind_pointer.py','setup_mind.py','mind_backup.py','backup_private.py','prepare_myworld.py','prepare_mind_myworld.py','prepare_mind_graph_training.py','mind_loop.py','collect_mind_fineweb.py'):
        shutil.copyfile(Path(__file__).with_name(name),source_dir/name)
    notices=Path(__file__).with_name('third-party-mind.md')
    if not notices.exists():notices=Path(__file__).parents[1]/'THIRD_PARTY_NOTICES.md'
    shutil.copyfile(notices,source_dir/'third-party-mind.md')
    project=Path(__file__).parents[1]
    for source,target in ((project/'requirements/training.txt','training-requirements.txt'),(project/'third-party/clef/LICENSE-APACHE-2.0','clef-LICENSE'),(project/'third-party/clef/NOTICE.md','clef-NOTICE.md')):
        if not source.exists():source=Path(__file__).with_name(target)
        shutil.copyfile(source,source_dir/target)
    for name,filename in (('workflow-policy.json','mind-knowledge-graph-v5.json'),('paper-framework.json','mind-paper-framework-v1.json')):
        policy=Path(__file__).with_name(name)
        if not policy.exists():policy=Path(__file__).parents[1]/'benchmarks'/filename
        if policy.exists():shutil.copyfile(policy,source_dir/name)
    if GENERATE_GRAPH:shutil.copytree(decoder,source_dir/'decoder',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(args.source_manifest,source_dir/'base-checksums.json')
    shutil.copyfile(Path(args.base)/'LICENSE',source_dir/'base-LICENSE')
    if args.source_description:shutil.copyfile(args.source_description,source_dir/'base-source-manifest.json')
    save_record(args.output/'data',args.output)
    save_record(source_dir,args.output)
    (args.output/'environment.txt').write_bytes(subprocess.check_output(['uv','pip','freeze','--python',os.sys.executable]))
    model,processor=DecisionModel.from_pretrained(model_name=args.base,max_seq_length=MAX_LENGTH,
        dtype=backbone_dtype,load_in_4bit=args.load_in_4bit,use_gradient_checkpointing=False,local_files_only=True,attn_implementation='sdpa')
    assert native_bf16 or forced_float32(model), 'T4 must use native FP32 activations, never pure FP16 autocast.'
    tok=getattr(processor,'tokenizer',processor);tok.padding_side='right'
    rows={s:load(args.data/f'{s}.jsonl') for s in ('train','dev','calibration','test')}
    collator=MindCollator(tok,processor,model)
    for split in rows:
        for i in range(0,len(rows[split]),args.batch):collator(rows[split][i:i+args.batch])
    print('MIND_DATA_ALIGNMENT_VERIFIED',sum(map(len,rows.values())),flush=True)
    results={}
    if args.baseline_run:
        previous=json.loads((args.baseline_run/'run-identity.json').read_text())
        for key in ('model_profile','base_model_id','source_base','source_files','data','seed','gpu'):assert previous[key]==identity[key],('Baseline identity changed',key)
        for key in ('base_precision','load_in_4bit','activation_precision','max_seq_length','task_adapter','generation_max_new_tokens','evaluation_batch'):
            assert previous['recipe'].get(key)==identity['recipe'].get(key)
        for file in set(('mind_data.py',adapter+'.py')):
            assert sha(args.baseline_run/'source'/file)==sha(Path(__file__).with_name(file))
        if GENERATE_GRAPH:
            assert previous['decoder']==identity['decoder']
            old=args.baseline_run/'source/mind_json.py';new=Path(__file__).with_name('mind_json.py')
            if sha(old)!=sha(new):
                assert args.candidate,'Normalization-only recovery must reuse completed weights.'
                def without_normalization(path):
                    tree=ast.parse(path.read_text());tree.body=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name!='consistent_graph'];return ast.dump(tree)
                assert without_normalization(old)==without_normalization(new),'Constrained decoding changed; normalization-only recovery is not valid.'
                identity['normalization_amendment']=dict(original_run=str(args.baseline_run),before_sha256=sha(old),after_sha256=sha(new),scope='Only normalized diagnostic graph changed; raw generation, constraints, prompts and primary scorer remain unchanged.')
                write(args.output/'run-identity.json',identity)
        assert (args.baseline_run/'environment.txt').read_bytes()==(args.output/'environment.txt').read_bytes(),'Baseline environment changed'
        assert evaluation_ast(args.baseline_run/'source/train_mind.py')==evaluation_ast(Path(__file__)),'Baseline evaluator changed'
    baseline_splits=() if args.probe_only else ('dev',) if args.stage=='candidate' else ('test',) if args.stage=='accept' else ('dev','test')
    for split in baseline_splits:
        name='original-'+split
        if args.baseline_run:
            folder=args.output/name;folder.mkdir()
            for filename in ('metrics.json','predictions.jsonl'):shutil.copyfile(args.baseline_run/name/filename,folder/filename)
            results[name]=json.loads((folder/'metrics.json').read_text())
            assert score(rows[split],load(folder/'predictions.jsonl'))['counts']==results[name]['counts']
            write(folder/'reuse-provenance.json',dict(original_run=str(args.baseline_run),files={f:sha(folder/f) for f in ('metrics.json','predictions.jsonl')},
                                                     reason='Pinned original baseline; same original weights, inputs, evaluator, environment and precision.'))
        else:
            results[name],_=evaluate(model,processor,rows[split],args.output/name,'generation',batch=evaluation_batch)
        save_record(args.output/name,args.output)
    # Original prompting is durably scored before creating any trainable adapter.
    if not args.probe_only:write(args.output/'original-baselines.json',results)
    if args.stage=='baseline':
        write(args.output/'summary.json',dict(protocol_id=manifest['protocol_id'],results=results,stage='baseline',reload_verified=False))
        del model,processor,collator;gc.collect();torch.cuda.empty_cache()
        write(args.output/'gpu-release.json',dict(allocated_gib=torch.cuda.memory_allocated()/2**30,reserved_gib=torch.cuda.memory_reserved()/2**30))
        finish_metadata(args);return
    if args.candidate:
        candidate_identity=json.loads((args.candidate/'run-identity.json').read_text())
        for key in ('model_profile','base_model_id','source_base'):assert candidate_identity[key]==identity[key],('Candidate model changed',key)
        assert candidate_identity['data']==identity['data'] and candidate_identity['source_files']==identity['source_files']
        for name,digest in candidate_identity['code_sha256'].items():
            if name=='mind_json.py' and digest!=identity['code_sha256'][name] and identity.get('normalization_amendment'):
                assert digest==identity['normalization_amendment']['before_sha256']
            elif name!='train_mind.py':assert identity['code_sha256'][name]==digest,'Candidate task implementation changed'
        assert evaluation_ast(args.candidate/'source/train_mind.py')==evaluation_ast(Path(__file__)),'Candidate evaluator changed'
        identity['selected_candidate']=dict(run=str(args.candidate),recipe=candidate_identity['recipe'],identity_sha256=sha(args.candidate/'run-identity.json'))
        identity['selected_candidate']['code_sha256']=candidate_identity['code_sha256']
        write(args.output/'run-identity.json',identity)
        adapter_path=args.candidate/'adapter'
        if args.stage=='candidate':
            training=json.loads((args.candidate/'training.json').read_text())
            assert training['steps']==args.steps and training['stop_reason']=='completed'
            shutil.copyfile(args.candidate/'training.json',args.output/'training.json')
            shutil.copytree(adapter_path,args.output/'adapter');adapter_path=args.output/'adapter'
            adapter_hashes={str(p.relative_to(adapter_path)):sha(p) for p in adapter_path.rglob('*') if p.is_file()}
            assert all(sha(args.candidate/'adapter'/name)==digest for name,digest in adapter_hashes.items())
            write(args.output/'training-reuse.json',dict(original_run=str(args.candidate),training_sha256=sha(args.candidate/'training.json'),adapter_sha256=adapter_hashes,optimizer_steps_repeated=0))
        del model,processor,collator;gc.collect();torch.cuda.empty_cache()
        model,processor=DecisionModel.from_pretrained(model_name=str(adapter_path),max_seq_length=MAX_LENGTH,
            dtype=backbone_dtype,load_in_4bit=args.load_in_4bit,use_gradient_checkpointing=False,local_files_only=True,attn_implementation='sdpa')
        assert native_bf16 or forced_float32(model)
        hidden=getattr(model._backbone().config,'text_config',model._backbone().config).hidden_size
        model.pointer_head=SpanPointer(hidden).to(next(model.parameters()).device)
        model.pointer_head.load_state_dict(load_file(str(adapter_path/'mind_pointer.safetensors')),strict=True)
    else:
        model=DecisionModel.get_peft_model(model,r=16,lora_alpha=16,lora_dropout=0,use_gradient_checkpointing=False,random_state=3407)
        if args.gradient_checkpointing:
            model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            # Checkpoint recomputation runs after compute_loss's attention context.
            torch.backends.cuda.enable_cudnn_sdp(False)
        if hasattr(model._backbone().model,'rope_deltas'):model._backbone().model.rope_deltas=None
        hidden=getattr(model._backbone().config,'text_config',model._backbone().config).hidden_size
        model.pointer_hidden_size=hidden;model.pointer_head=SpanPointer(hidden).to(next(model.parameters()).device)
        for name,param in model.named_parameters():
            param.requires_grad_(name.startswith(('head.','pointer_head.')) or 'lora_' in name)
        assert not any(param.requires_grad for name,param in model.named_parameters() if '.visual.' in name)
        started=time.monotonic();gradient_evidence={};termination=dict(reason=None)
        previous_seconds=restored['training_seconds'] if restored else 0.
        if restored:
            collator.visits=Counter(restored['visits']);collator.stage_samples=Counter(restored['stage_samples'])

        class Progress(TrainerCallback):
            def on_pre_optimizer_step(self,args_,state,control,**kwargs):
                if gradient_evidence:return
                for group,match in (('lora',lambda n:'lora_' in n),('decision',lambda n:n.startswith('head.')),('pointer',lambda n:n.startswith('pointer_head.'))):
                    norms=[param.grad.detach().float().norm().item() for name,param in model.named_parameters() if match(name) and param.grad is not None]
                    assert norms and all(torch.isfinite(torch.tensor(norms))) and max(norms)>0,('No finite nonzero gradients',group)
                    gradient_evidence[group]=max(norms)
                write(args.output/'gradient-evidence.json',gradient_evidence)
            def on_step_end(self,args_,state,control,**kwargs):
                if time.monotonic()-started>args.max_minutes*60:
                    control.should_training_stop=True;control.should_save=not args.probe_only;termination['reason']='time_limit'
            def on_log(self,args_,state,control,logs=None,**kwargs):
                telemetry=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
                temperature=int(telemetry.split(',')[0])
                if temperature>=args.max_gpu_temperature:
                    control.should_training_stop=True;control.should_save=not args.probe_only;termination['reason']='thermal_limit'
                with (args.output/'progress.jsonl').open('a') as f:
                    f.write(compact(dict(step=state.global_step,logs=logs,loss_components=getattr(trainer,'latest_components',{}),
                                        seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                                        gpu_telemetry_temperature_memory_MiB_utilization=telemetry,thermal_stop=temperature>=args.max_gpu_temperature))+'\n')
            def on_save(self,args_,state,control,**kwargs):
                checkpoint=args.output/'checkpoints'/f'checkpoint-{state.global_step}'
                write(checkpoint/'mind-training-state.json',dict(identity=identity,step=state.global_step,
                    visits=dict(collator.visits),stage_samples=dict(collator.stage_samples),
                    training_seconds=previous_seconds+time.monotonic()-started))
                write(checkpoint/'checkpoint-manifest.json',{str(p.relative_to(checkpoint)):dict(bytes=p.stat().st_size,sha256=sha(p))
                    for p in sorted(checkpoint.rglob('*')) if p.is_file() and p.name!='checkpoint-manifest.json'})
                if LOCAL_WEIGHTS:
                    relative=Path('progress-snapshots')/('step-'+str(state.global_step))
                    folder=copy_run_metadata(args.output,args.output/relative)
                    trainer_state=args.output/'checkpoints'/f'checkpoint-{state.global_step}'/'trainer_state.json'
                    if trainer_state.exists():shutil.copyfile(trainer_state,folder/'trainer_state.json')
                    save_record(folder,args.output)

        collator.training=True
        trainer=MindTrainer(model=model,processing_class=processor,train_dataset=rows['train'],data_collator=collator,
            callbacks=[Progress()],head_learning_rate=1e-3,
            args=TrainingArguments(output_dir=str(args.output/'checkpoints'),per_device_train_batch_size=args.batch,
                gradient_accumulation_steps=args.accumulation,max_steps=args.steps,learning_rate=2e-4,warmup_steps=min(5,args.steps//10),
                lr_scheduler_type='cosine',bf16=native_bf16,fp16=False,logging_steps=1 if args.probe_only else 5,save_steps=args.checkpoint_steps,
                save_strategy='no' if args.probe_only else 'steps',save_total_limit=3,
                report_to='none',seed=3407,dataloader_num_workers=0,remove_unused_columns=False))
        trainer.null_loss_weight=args.null_loss_weight
        torch.cuda.reset_peak_memory_stats()
        train_result=trainer.train(resume_from_checkpoint=str(args.resume_checkpoint) if args.resume_checkpoint else None)
        write(args.output/'training.json',dict(metrics=train_result.metrics,steps=trainer.state.global_step,requested_steps=args.steps,
              time_limit_reached=termination['reason']=='time_limit',stop_reason=termination['reason'] or 'completed',wall_seconds=previous_seconds+time.monotonic()-started,
              peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,gradients=gradient_evidence,generation_stage_samples=dict(collator.stage_samples),documents_sampled=len(collator.visits)))
        if trainer.state.global_step<args.steps or termination['reason']=='thermal_limit':
            if not args.probe_only:trainer.save_model(str(args.output/'adapter'))
            del trainer,collator,model,processor;gc.collect();torch.cuda.empty_cache()
            write(args.output/'gpu-release.json',dict(allocated_gib=torch.cuda.memory_allocated()/2**30,reserved_gib=torch.cuda.memory_reserved()/2**30))
            finish_metadata(args)
            raise RuntimeError('training_stopped_before_quality_evaluation')
        if args.probe_only:
            del trainer,collator,model,processor;gc.collect();torch.cuda.empty_cache()
            write(args.output/'gpu-release.json',dict(allocated_gib=torch.cuda.memory_allocated()/2**30,reserved_gib=torch.cuda.memory_reserved()/2**30))
            finish_metadata(args)
            print('MIND_PROBE_COMPLETED_NO_WEIGHTS_RELEASED',flush=True)
            return
        trainer.save_model(str(args.output/'adapter'))
        save_record(args.output/'adapter',args.output)
        del trainer,collator
        adapter_path=args.output/'adapter'
    evaluation_splits=('dev',) if args.stage=='candidate' else ('test',) if args.stage=='accept' else ('dev','test')
    reload_split=evaluation_splits[-1]
    for mode in ('pointer','generation'):
        for split in evaluation_splits:
            name='trained-'+mode+'-'+split
            results[name],preds=evaluate(model,processor,rows[split],args.output/name,mode,batch=evaluation_batch)
            if name=='trained-pointer-'+reload_split:reload_reference=preds
            if name=='trained-generation-'+reload_split:generation_reload_reference=preds
            save_record(args.output/name,args.output)
    del model,processor;gc.collect();torch.cuda.empty_cache()
    model,processor=DecisionModel.from_pretrained(model_name=str(adapter_path),max_seq_length=MAX_LENGTH,
        dtype=backbone_dtype,load_in_4bit=args.load_in_4bit,use_gradient_checkpointing=False,local_files_only=True,attn_implementation='sdpa')
    assert native_bf16 or forced_float32(model)
    model.pointer_head=SpanPointer(hidden).to(next(model.parameters()).device)
    model.pointer_head.load_state_dict(load_file(str(adapter_path/'mind_pointer.safetensors')),strict=True)
    _,actual=evaluate(model,processor,rows[reload_split],args.output/('reload-pointer-'+reload_split),'pointer',batch=evaluation_batch)
    identical=[p['prediction'] for p in actual]==[p['prediction'] for p in reload_reference]
    max_difference=max(abs(a-b) for x,y in zip(actual,reload_reference) for a,b in zip(x['status_logits'],y['status_logits']))
    _,generation_actual=evaluate(model,processor,rows[reload_split],args.output/('reload-generation-'+reload_split),'generation',batch=evaluation_batch)
    generation_identical=[p['prediction'] for p in generation_actual]==[p['prediction'] for p in generation_reload_reference]
    generation_text_identical=[p['raw_output'] for p in generation_actual]==[p['raw_output'] for p in generation_reload_reference]
    write(args.output/'reload-verification.json',dict(exact_predictions_match=identical,max_status_logit_difference=max_difference,records=len(actual),
                                                    generation_exact_predictions_match=generation_identical,generation_raw_text_match=generation_text_identical))
    assert identical and max_difference<.01,'Reload changed Mind outputs.'
    assert generation_identical,'Reload changed Mind generation.'
    for mode in ('pointer','generation'):
        save_record(args.output/('reload-'+mode+'-'+reload_split),args.output)
    write(args.output/'summary.json',dict(scope=manifest['limitations'],protocol_id=manifest['protocol_id'],results=results,reload_verified=True,stage=args.stage))
    del model,processor;gc.collect();torch.cuda.empty_cache()
    write(args.output/'gpu-release.json',dict(allocated_gib=torch.cuda.memory_allocated()/2**30,
        reserved_gib=torch.cuda.memory_reserved()/2**30,phase='model verification complete; final backup pending'))
    finish_metadata(args)
    print('MIND_FEASIBILITY_COMPLETED',flush=True)


if __name__=='__main__':main(args)
