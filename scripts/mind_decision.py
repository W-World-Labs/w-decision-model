"""MIT training adapter for the original Apache-2.0 Clef schema head.

Uses native Transformers and PEFT. No Unsloth code or checkpoints are loaded.
Model/data rights remain separate from the adapter's software license.
"""
from contextlib import contextmanager
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoImageProcessor, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, AutoVideoProcessor, BitsAndBytesConfig, Qwen3VLProcessor, Trainer, set_seed
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training, set_peft_model_state_dict
from clef_schema import ClefModel, JointSchemaHead, collate_records, encode_record, question_options

FORMAT='mind-hf-clef-v1'


def is_bfloat16_supported():
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)


def forced_float32(model):return model.decision_config['activation_dtype']=='float32'
def amp_dtype(model,device=None):return None if forced_float32(model) else torch.bfloat16


@contextmanager
def no_cudnn_attention():
    # Checkpoint recomputation also observes this setting in the maintained trainer.
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel([SDPBackend.MATH,SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):yield


def _target(value,question):
    ids=[k for k,_ in question_options(question)]
    if isinstance(value,dict) and 'probabilities' in value:value=value['probabilities']
    if isinstance(value,dict):
        if set(value)-set(ids):raise ValueError('Gold contains an unknown option.')
        values=[float(value.get(k,0)) for k in ids]
    elif question['type']=='noul' and isinstance(value,(bool,int,float)):
        p=float(value);values=[p,1-p]
    elif question['type']=='score' and isinstance(value,(int,float)):
        # Scores between adjacent ordinal options retain soft supervision.
        values=[max(0.,1-abs(i-float(value))) for i in range(len(ids))]
    else:
        key=str(value).lower() if isinstance(value,bool) else str(value)
        if key not in ids:raise ValueError('Gold is not an allowed option.')
        values=[float(k==key) for k in ids]
    # Published typed-decisions probabilities are rounded to six decimals.
    if not all(math.isfinite(v) and v>=0 for v in values) or not math.isclose(sum(values),1.,abs_tol=1e-5):
        raise ValueError('Gold must be a normalized probability distribution.')
    return [v/sum(values) for v in values]


class DecisionCollator:
    def __init__(self,pad_token_id,tokenizer=None,max_len=None,permute_fields=False):
        if permute_fields:raise ValueError('Field permutation is not part of this recipe.')
        self.pad_token_id,self.max_len=pad_token_id,max_len

    def __call__(self,items):
        if self.max_len is not None and any(len(x['input_ids'])>self.max_len for x in items):
            raise ValueError('Decision input exceeds max_len; truncation is prohibited.')
        batch=collate_records([x['record'] for x in items],self.pad_token_id,torch.device('cpu'))
        batch['targets']=[x['targets'] for x in items]
        return batch


class DecisionModel(torch.nn.Module):
    def __init__(self,encoder,processor,config,head_config):
        super().__init__()
        self.encoder,self.processor,self.decision_config=encoder,processor,config
        self.head_config=head_config
        self.head=JointSchemaHead(**head_config).to(device=next(encoder.parameters()).device,dtype=torch.float32)
        self.config=encoder.config
        self.is_clef=True
        if 'cpu' in getattr(encoder,'hf_device_map',{}).values():self.hf_device_map=encoder.hf_device_map

    @property
    def language_model(self):return self.encoder

    def _backbone(self):return self.encoder.get_base_model() if isinstance(self.encoder,PeftModel) else self.encoder

    def forward(self,**batch):
        return ClefModel.forward(self,batch)

    @classmethod
    def from_pretrained(cls,model_name,max_seq_length=4096,load_in_4bit=True,dtype=None,
                        use_gradient_checkpointing=False,revision=None,local_files_only=False,attn_implementation='sdpa'):
        path=Path(model_name)
        saved=path/'mind_decision_config.json'
        if (path/'adapter_config.json').exists() and not saved.exists():
            raise ValueError('This adapter predates the MIT backend; retrain with the new implementation.')
        config=json.loads(saved.read_text()) if saved.exists() else None
        if config is not None and config.get('format')!=FORMAT:raise ValueError('Unsupported decision adapter format.')
        base=config['base_model'] if config else str(model_name)
        revision=config['revision'] if config else revision
        if config and (config['max_len']!=max_seq_length or config['load_in_4bit']!=load_in_4bit):
            raise ValueError('Saved decision recipe differs from the requested recipe.')
        dtype=dtype or (torch.bfloat16 if is_bfloat16_supported() else torch.float32)
        if dtype not in (torch.bfloat16,torch.float32):raise ValueError('Use BF16 or FP32 activations; FP16 is unsupported.')
        if config and config['activation_dtype']!=str(dtype).removeprefix('torch.'):
            raise ValueError('Saved activation precision differs from the requested precision.')
        common=dict(revision=revision,local_files_only=local_files_only,trust_remote_code=False)
        hf_config=AutoConfig.from_pretrained(base,**common)
        qwen4=hf_config.model_type=='qwen4_moe'
        if qwen4 and load_in_4bit:
            raise ValueError('Qwen4 packed MoE experts are not quantized by this bitsandbytes recipe; use original weights without --load-in-4bit.')
        multimodal=hasattr(hf_config,'vision_config')
        source=str(path) if config else base
        if qwen4 and not saved.exists():
            # Qwen's reference tokenizer has no character-offset API. Keep the
            # official compatibility tokenizer and image preprocessing together;
            # never execute model-repository Python code.
            tokenizer=AutoTokenizer.from_pretrained(base,subfolder='tokenizer-compat',**common)
            processor=Qwen3VLProcessor(tokenizer=tokenizer,chat_template=tokenizer.chat_template,
                image_processor=AutoImageProcessor.from_pretrained(base,**common),
                video_processor=AutoVideoProcessor.from_pretrained(base,**common))
        else:
            processor=(AutoProcessor if multimodal else AutoTokenizer).from_pretrained(source,**({} if config else {'revision':revision}),local_files_only=local_files_only,trust_remote_code=False)
        tok=getattr(processor,'tokenizer',processor)
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        # Native torch operators keep offline runs independent of Hub kernel downloads.
        options=dict(config=hf_config,dtype=dtype,attn_implementation=attn_implementation,use_kernels=False,**common)
        # The automatic MoE selector queries CUDA properties absent in torch 2.8.
        if qwen4:options['experts_implementation']='eager'
        auto_model=AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
        cpu_ngram=qwen4 and torch.cuda.is_available()
        if load_in_4bit:
            options['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
            options['device_map']={'':torch.cuda.current_device()}
        elif cpu_ngram:
            # Qwen4 performs this frozen lookup on its weight's device. Map tensors
            # directly so Accelerate never stages the entire n-gram table on GPU.
            with torch.device('meta'):
                skeleton=auto_model.from_config(hf_config,dtype=dtype,attn_implementation=attn_implementation,experts_implementation='eager')
            options['device_map']={name:('cpu' if name.endswith('.ngram_embedding.weight') else torch.cuda.current_device())
                for name,_ in list(skeleton.named_parameters())+list(skeleton.named_buffers())}
            if 'cpu' not in options['device_map'].values():raise ValueError('Qwen4 n-gram placement target is missing.')
            del skeleton
        encoder=auto_model.from_pretrained(base,**options)
        if not load_in_4bit and not cpu_ngram:encoder.to('cuda' if torch.cuda.is_available() else 'cpu')
        encoder.config.use_cache=False
        config=config or dict(format=FORMAT,max_len=max_seq_length,base_model=base,revision=revision or getattr(hf_config,'_commit_hash',None),
            load_in_4bit=load_in_4bit,activation_dtype=str(dtype).removeprefix('torch.'),temperature=[1.,1.,1.])
        hidden=getattr(hf_config,'text_config',hf_config).hidden_size
        head_config=json.loads((path/'joint_head_config.json').read_text()) if saved.exists() else dict(hidden_size=hidden,width=512,routing_layers=2,layers=4,heads=8,feedforward=2048)
        if config and saved.exists():
            # PEFT's automatic inference redispatch would undo the training map.
            placement=encoder.__dict__.pop('hf_device_map',None) if cpu_ngram else None
            backbone=encoder
            try:encoder=PeftModel.from_pretrained(backbone,str(path),is_trainable=True)
            finally:
                if placement is not None:backbone.hf_device_map=placement
        model=cls(encoder,processor,config,head_config)
        if saved.exists():model.head.load_state_dict(load_file(str(path/'joint_head.safetensors')),strict=True)
        if use_gradient_checkpointing:encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        return model,processor

    @staticmethod
    def get_peft_model(model,r,lora_alpha,lora_dropout=0,use_gradient_checkpointing=True,random_state=3407):
        if isinstance(model.encoder,PeftModel):raise ValueError('LoRA is already attached.')
        set_seed(random_state)
        if model.decision_config['load_in_4bit']:
            model.encoder=prepare_model_for_kbit_training(model.encoder,use_gradient_checkpointing=bool(use_gradient_checkpointing),gradient_checkpointing_kwargs={'use_reentrant':False})
        else:
            model.encoder.requires_grad_(False)
            if use_gradient_checkpointing:model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        names={'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj','in_proj_qkv','in_proj_z','in_proj_b','in_proj_a','out_proj'}
        targets=[name for name,module in model.encoder.named_modules() if isinstance(module,torch.nn.Linear) and name.rsplit('.',1)[-1] in names and '.visual.' not in name]
        if not targets:raise ValueError('No text-backbone LoRA targets found.')
        model.encoder=get_peft_model(model.encoder,LoraConfig(r=r,lora_alpha=lora_alpha,lora_dropout=lora_dropout,target_modules=targets,bias='none',task_type='CAUSAL_LM'))
        model.head.requires_grad_(True)
        return model

    @staticmethod
    def build_dataset(records,processor,model):
        tok=getattr(processor,'tokenizer',processor);items=[]
        for row in records:
            row=dict(row)
            for key in ('questions','gold'):
                if isinstance(row.get(key),str):row[key]=json.loads(row[key])
            # Encode the whole record, then check length. Clef's optional truncation
            # is deliberately not used by the application.
            encoded=encode_record(tok,row,max_length=2**63-1,processor=processor)
            if len(encoded.input_ids)>model.decision_config['max_len']:
                raise ValueError(f"Decision record {encoded.record_id} exceeds max_len; truncation is prohibited.")
            targets=[];labels=[]
            for q in encoded.questions:
                question=row['questions'][q.question_id]
                gold=row.get('gold',{}).get(q.question_id)
                target=_target(gold,question) if 'gold' in row else None
                targets.append(target)
                if isinstance(gold,dict) and 'label' in gold:
                    label=str(gold['label']).lower() if isinstance(gold['label'],bool) else str(gold['label'])
                    labels.append(q.option_ids.index(label))
                else:labels.append(None if target is None else max(range(len(target)),key=target.__getitem__))
            items.append(dict(record=encoded,input_ids=encoded.input_ids,targets=targets,labels=labels))
        return items,dict(records=len(items),skipped=0,truncated=0)

    @staticmethod
    def for_inference(model):model.eval()

    @staticmethod
    def predict(model,processor,state,questions,**media):
        items,_=DecisionModel.build_dataset([dict(state=state,questions=questions,**media)],processor,model)
        logits,flat=decision_logits(model,processor,items)
        temperatures=served_temperatures(model.decision_config,logits,flat)
        output={}
        for q,z,t in zip(items[0]['record'].questions,logits,temperatures):
            p=(z/t).softmax(-1);index=int(p.argmax());answer=q.option_ids[index]
            if q.question_type==0:answer=answer=='true'
            elif q.question_type==2:answer=int(answer)
            output[q.question_id]=dict(answer=answer,confidence=float(p[index]),probabilities=dict(zip(q.option_ids,p.tolist())))
        return output

    @staticmethod
    def evaluate(model,processor,items,batch_size=2):
        logits,flat=decision_logits(model,processor,items,batch_size)
        return decision_metrics(logits,flat,served_temperatures(model.decision_config,logits,flat))

    @staticmethod
    def calibrate(model,processor,items,batch_size=2):
        logits,flat=decision_logits(model,processor,items,batch_size)
        before=decision_metrics(logits,flat,served_temperatures(model.decision_config,logits,flat))
        temperatures=[]
        for qtype in range(3):
            subset=[(z,x) for z,x in zip(logits,flat) if x['qtype']==qtype]
            if not subset:temperatures.append(1.);continue
            grid=[math.exp(i/20) for i in range(-60,61)]
            def nll(t):return sum(float(-(torch.tensor(x['target'])*(z/t).log_softmax(-1)).sum()) for z,x in subset)/len(subset)
            temperatures.append(min(grid,key=nll))
        model.decision_config['temperature']=temperatures
        return dict(temperature=temperatures,before=before,after=decision_metrics(logits,flat,served_temperatures(model.decision_config,logits,flat)))

    def save_pretrained(self,save_directory,**kwargs):
        if not isinstance(self.encoder,PeftModel):raise ValueError('Save a trained LoRA adapter, not the original checkpoint.')
        path=Path(save_directory);path.mkdir(parents=True,exist_ok=True)
        self.encoder.save_pretrained(path,safe_serialization=True)
        self.processor.save_pretrained(path)
        save_file({k:v.detach().cpu().contiguous() for k,v in self.head.state_dict().items()},str(path/'joint_head.safetensors'))
        for name,value in (('mind_decision_config.json',self.decision_config),('joint_head_config.json',self.head_config)):
            (path/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


@torch.no_grad()
def decision_logits(model,processor,items,batch_size=2):
    tok=getattr(processor,'tokenizer',processor);device=next(model.parameters()).device
    collator=DecisionCollator(tok.pad_token_id,max_len=model.decision_config['max_len'])
    was_training=model.training;model.eval();logits=[];flat=[]
    try:
        for start in range(0,len(items),batch_size):
            part=items[start:start+batch_size];batch=collator(part)
            batch={k:({n:v.to(device) for n,v in value.items()} if k=='media' else value.to(device) if torch.is_tensor(value) else value) for k,value in batch.items()}
            with no_cudnn_attention(),torch.autocast(device.type,dtype=amp_dtype(model) or torch.float32,enabled=not forced_float32(model)):
                values=model(**batch)
            for row,(item,outputs) in enumerate(zip(part,values),start):
                for q,target,label,z in zip(item['record'].questions,item['targets'],item['labels'],outputs):
                    logits.append(z.detach().float().cpu())
                    flat.append(dict(row=row,qtype=q.question_type,target=target,label=label))
    finally:model.train(was_training)
    return logits,flat


def served_temperatures(config,logits,items):
    types=[q.question_type for x in items for q in x['record'].questions] if items and 'record' in items[0] else [x['qtype'] for x in items]
    if len(types)!=len(logits):raise ValueError('Decision temperature alignment failed.')
    values=config.get('temperature',[1.,1.,1.])
    if not all(math.isfinite(t) and t>0 for t in values):raise ValueError('Invalid calibration temperatures.')
    return [values[t] for t in types]


def decision_metrics(logits,items,temperatures):
    if not logits or not len(logits)==len(items)==len(temperatures):raise ValueError('Metrics need aligned nonempty decisions.')
    total=len(items);correct=0;nll=0.;brier=0.;bins=[[] for _ in range(15)]
    for z,item,t in zip(logits,items,temperatures):
        if item['target'] is None:raise ValueError('Evaluation requires gold targets.')
        p=(z/t).softmax(-1);target=torch.tensor(item['target']);ok=int(p.argmax())==item['label'];confidence=float(p.max())
        correct+=ok;nll+=float(-(target*p.clamp_min(1e-12).log()).sum());brier+=float(((p-target)**2).sum())
        bins[min(14,int(confidence*15))].append((confidence,int(ok)))
    ece=sum(abs(sum(c-a for c,a in bucket)) for bucket in bins)/total
    return dict(accuracy=correct/total,nll=nll/total,brier=brier/total,ece15=ece,decisions=total)


class LengthGroupedSampler(torch.utils.data.Sampler):
    def __init__(self,lengths,batch_size,seed):self.lengths,self.batch_size,self.seed,self.epoch=lengths,batch_size,seed,0
    def __len__(self):return len(self.lengths)
    def set_epoch(self,epoch):self.epoch=epoch
    def __iter__(self):
        from transformers.trainer_pt_utils import get_length_grouped_indices
        generator=torch.Generator().manual_seed(self.seed+self.epoch)
        return iter(get_length_grouped_indices(self.lengths,self.batch_size,generator=generator))


class DecisionTrainer(Trainer):
    def __init__(self,*args,head_learning_rate=1e-3,**kwargs):
        self.head_learning_rate=head_learning_rate
        model=kwargs['model'];processor=kwargs['processing_class'];tok=getattr(processor,'tokenizer',processor)
        kwargs.setdefault('data_collator',DecisionCollator(tok.pad_token_id,max_len=model.decision_config['max_len']))
        kwargs['args'].remove_unused_columns=False
        if forced_float32(model) and (kwargs['args'].fp16 or kwargs['args'].bf16):raise ValueError('FP32 activation recipe requires fp16=False and bf16=False.')
        super().__init__(*args,**kwargs)
        self.model_accepts_loss_kwargs=False

    def _move_model_to_device(self,model,device):
        if not model.decision_config['load_in_4bit'] and not hasattr(model,'hf_device_map'):
            super()._move_model_to_device(model,device)

    def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
        with no_cudnn_attention():outputs=model(**inputs)
        losses=[]
        for values,targets in zip(outputs,inputs['targets']):
            for z,target in zip(values,targets):
                if target is None:raise ValueError('Training requires gold targets.')
                losses.append(-(torch.as_tensor(target,device=z.device,dtype=torch.float32)*z.float().log_softmax(-1)).sum())
        loss=torch.stack(losses).mean()
        if not torch.isfinite(loss):raise ValueError('Non-finite decision loss.')
        return (loss,{'loss':loss,'logits':outputs}) if return_outputs else loss

    def create_optimizer(self):
        if self.optimizer is None:
            groups=[]
            for head in (False,True):
                params=[p for n,p in self.model.named_parameters() if p.requires_grad and n.startswith(('head.','pointer_head.'))==head]
                if params:groups.append(dict(params=params,lr=self.head_learning_rate if head else self.args.learning_rate,weight_decay=self.args.weight_decay))
            cls,options=self.get_optimizer_cls_and_kwargs(self.args,self.model)
            self.optimizer=cls(groups,**options)
        return self.optimizer

    def _save(self,output_dir=None,state_dict=None):
        path=Path(output_dir or self.args.output_dir);self.model.save_pretrained(path)
        torch.save(self.args,path/'training_args.bin')

    def _load_from_checkpoint(self,resume_from_checkpoint,model=None):
        model=model or self.model;path=Path(resume_from_checkpoint)
        config=json.loads((path/'mind_decision_config.json').read_text())
        if config!=model.decision_config:raise ValueError('Checkpoint decision recipe differs.')
        state=load_file(str(path/'adapter_model.safetensors'))
        if set(state)!=set(get_peft_model_state_dict(model.encoder)):
            raise ValueError('Incomplete or unexpected LoRA checkpoint tensors.')
        result=set_peft_model_state_dict(model.encoder,state,adapter_name='default')
        if result.unexpected_keys:raise ValueError('Unexpected LoRA checkpoint keys.')
        model.head.load_state_dict(load_file(str(path/'joint_head.safetensors')),strict=True)
