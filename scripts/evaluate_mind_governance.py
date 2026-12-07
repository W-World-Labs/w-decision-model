"""Original BF16 / frozen Mind generation baseline on the governance benchmark.

This evaluates JSON generation only, not the task-specific status/pointer heads.
References are not loaded by the model process; scoring is a separate command.
"""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse
import fcntl
import json
import re
from pathlib import Path
import subprocess
import time
from mind_decision import DecisionModel
from mind_decision import no_cudnn_attention
import torch


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--split',choices=('dev','test'),default='dev')
    p.add_argument('--batch',type=int,default=2);p.add_argument('--max-new-tokens',type=int,default=384)
    args=p.parse_args();assert 1<=args.batch<=4 and 32<=args.max_new_tokens<=1024
    expected_gpu=os.environ.get('MIND_GPU_UUID','')
    assert re.fullmatch(r'GPU-[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}',expected_gpu),'Set MIND_GPU_UUID to the explicitly authorized device UUID.'
    lock=Path('/private/decision-runs/benchmark/gpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
    assert gpu[0].strip()==expected_gpu and int(gpu[1])<=2048,'Authorized GPU identity/free-memory check failed'
    protocol=json.loads((args.data/'protocol.json').read_text());assert protocol['protocol_id']=='mind-arxiv-governance-v1'
    rows=[json.loads(line) for line in (args.data/(args.split+'.jsonl')).read_text().splitlines()]
    args.output.mkdir(parents=True,exist_ok=False)
    saved_config=Path(args.base)/'mind_decision_config.json'
    decision_limit=json.loads(saved_config.read_text())['max_len'] if saved_config.exists() else 4096
    model,processor=DecisionModel.from_pretrained(model_name=args.base,max_seq_length=decision_limit,dtype=torch.bfloat16,load_in_4bit=False,
        use_gradient_checkpointing=False,local_files_only=True,attn_implementation='sdpa')
    tok=getattr(processor,'tokenizer',processor);tok.padding_side='left';model.eval();predictions=[];excluded=[];wall=0;output_tokens=0
    for begin in range(0,len(rows),args.batch):
        batch=rows[begin:begin+args.batch];admitted=[];prompts=[]
        for row in batch:
            prompt=tok.apply_chat_template([dict(role='system',content=protocol['instruction']),dict(role='user',content=json.dumps(row['input'],ensure_ascii=False))],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            if len(tok(prompt,add_special_tokens=False)['input_ids'])+args.max_new_tokens>4096:
                excluded.append(dict(case_id=row['case_id'],reason='unsupported_context_length'));continue
            admitted.append(row);prompts.append(prompt)
        if not admitted:continue
        encoded=tok(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to(next(model.parameters()).device)
        torch.cuda.synchronize();started=time.perf_counter()
        with torch.inference_mode(),no_cudnn_attention(),torch.autocast('cuda',dtype=torch.bfloat16):
            result=model.encoder.generate(**encoded,max_new_tokens=args.max_new_tokens,do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize();wall+=time.perf_counter()-started;tokens=result[:,encoded['input_ids'].shape[1]:]
        texts=tok.batch_decode(tokens,skip_special_tokens=True)
        for row,text,ids in zip(admitted,texts,tokens.tolist()):
            try:prediction=json.loads(text)
            except ValueError:prediction=None
            predictions.append(dict(case_id=row['case_id'],prediction=prediction,raw_output=text,generated_length=len(ids)))
            output_tokens+=sum(t!=tok.pad_token_id for t in ids)
        print('GOVERNANCE_EVAL',min(begin+args.batch,len(rows)),len(rows),flush=True)
    (args.output/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in predictions))
    (args.output/'coverage.json').write_text(json.dumps(dict(split=args.split,records=len(rows),predictions=len(predictions),excluded=excluded,wall_seconds=wall,
        output_tokens=output_tokens,output_tps=output_tokens/max(wall,1e-9),scope='Generation-only governance JSON, not decision/pointer head evaluation.'),indent=2)+'\n')

if __name__=='__main__':main()
