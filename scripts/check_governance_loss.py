import os
import json
from pathlib import Path
import torch
from mind_decision import DecisionModel
from mind_decision import no_cudnn_attention
from governance_common import BASE,REVISION
model,processor=DecisionModel.from_pretrained(model_name=BASE,revision=REVISION,max_seq_length=16384,load_in_4bit=False,dtype=torch.bfloat16)
model=DecisionModel.get_peft_model(model,r=32,lora_alpha=32,lora_dropout=0,use_gradient_checkpointing=True,random_state=3407)
tok=getattr(processor,'tokenizer',processor)
texts=['Classify this product. '+('A blue notebook. '*20),'Correct this table cell. '+('The value is abc. '*30)]
targets=['{"decision":"same"}','{"decision":"keep","value":"abc"}']
prefix=[tok(x,add_special_tokens=False)['input_ids'] for x in texts]
target=[tok(x+tok.eos_token,add_special_tokens=False)['input_ids'] for x in targets]
ids=[a+b for a,b in zip(prefix,target)];width=max(map(len,ids));keep=max(map(len,target))+1
inputs={'input_ids':torch.tensor([[tok.pad_token_id]*(width-len(x))+x for x in ids],device='cuda'),'attention_mask':torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in ids],device='cuda')}
labels=torch.tensor([[-100]*(width-len(b))+b for b in target],device='cuda')
chosen=[(n,p) for n,p in model.named_parameters() if p.requires_grad and 'lora_B' in n][:3]
results=[];grads=[]
for slim in (False,True):
 model.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 with torch.autocast('cuda',dtype=torch.bfloat16),no_cudnn_attention():
  output=model.encoder(**inputs,labels=labels[:,-keep:] if slim else labels,use_cache=False,**({'logits_to_keep':keep} if slim else {}))
  loss=output.loss
 with no_cudnn_attention():loss.backward()
 grads.append([p.grad.detach().float().cpu().clone() for n,p in chosen])
 results.append({'answer_only':slim,'loss':float(loss.detach()),'peak_gib':torch.cuda.max_memory_allocated()/1024**3})
 del output,loss
error=max(float((a-b).abs().max()/a.abs().max().clamp_min(1e-8)) for a,b in zip(*grads))
report={'trials':results,'max_relative_gradient_difference':error,'full_sequence':width,'kept_positions':keep}
Path('/content/answer-loss-check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
assert abs(results[0]['loss']-results[1]['loss'])<.005 and error<.03,report
print('ANSWER_LOSS_EQUIVALENCE_OK',flush=True)
