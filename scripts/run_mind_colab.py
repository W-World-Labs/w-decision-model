"""Explicit authorized Colab runner; executes the maintained Mind trainer.

Run synchronously in a notebook/kernel cell. No fake activity or keep-alive loop.
Requires setup_mind.py's environment and an authorized CUDA GPU. All artifacts stay
private in the selected work directory until the operator retrieves them.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from mind_data import prepare, sha
from mind_models import MODEL_PROFILES, require_training_support, tokenizer_directory, verify_model_config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-profile',choices=MODEL_PROFILES,default='test')
    parser.add_argument('--work',type=Path,required=True)
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--data',type=Path,help='Existing reviewed, tokenizer-compatible data directory.')
    inputs.add_argument('--synthetic-diagnostic',action='store_true',help='Programmatic engineering data only; not real-world quality training.')
    parser.add_argument('--steps',type=int,default=60)
    parser.add_argument('--max-minutes',type=float,default=30)
    parser.add_argument('--resume-checkpoint',type=Path)
    parser.add_argument('--baseline-run',type=Path)
    parser.add_argument('--output-name',default='train')
    parser.add_argument('--load-in-4bit',action='store_true',help='Explicit T4 low-memory pilot with native FP32 activations.')
    args=parser.parse_args()
    require_training_support(args.model_profile)
    assert 1<=args.steps<=120 and 0<args.max_minutes<=60
    assert args.output_name and Path(args.output_name).name==args.output_name and args.output_name not in ('.','..')
    assert not args.resume_checkpoint or args.baseline_run
    # Check hardware before any download or output creation.
    import torch
    assert torch.cuda.is_available(), 'Select an authorized GPU runtime first.'
    assert torch.cuda.is_bf16_supported(including_emulation=False) or args.load_in_4bit, 'T4 requires --load-in-4bit; pure FP16 training is not supported.'
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(0),memory_gib=torch.cuda.get_device_properties(0).total_memory/2**30)),flush=True)
    os.umask(0o077)
    work=args.work.resolve();work.mkdir(parents=True,exist_ok=True)
    output=work/args.output_name
    assert not output.exists(), 'Use a new output-name; never overwrite a training run.'
    base=work/'base';source=work/'base-checksums.json';description=work/'base-source.json'
    from huggingface_hub import HfApi, snapshot_download
    repo=MODEL_PROFILES[args.model_profile]['model_id']
    if description.exists():
        origin=json.loads(description.read_text());assert origin['repo']==repo
    else:
        origin=dict(repo=repo,revision=HfApi().model_info(repo).sha,license_url=f'https://huggingface.co/{repo}/blob/main/LICENSE')
        description.write_text(json.dumps(origin,indent=2)+'\n')
    snapshot_download(repo_id=repo,revision=origin['revision'],local_dir=base,
        allow_patterns=['*.safetensors','*.json','*.jinja','*.txt','LICENSE','README.md'])
    verify_model_config(args.model_profile,base)
    files=[p for p in sorted(base.rglob('*')) if p.is_file() and '.cache' not in p.relative_to(base).parts]
    checks=[dict(path=str(p.relative_to(base)),size=p.stat().st_size,sha256=sha(p)) for p in files]
    if source.exists():assert json.loads(source.read_text())==checks, 'Downloaded source changed.'
    else:source.write_text(json.dumps(checks,indent=2)+'\n')
    data=args.data.resolve() if args.data else work/'synthetic-data'
    if args.synthetic_diagnostic:
        if not data.exists():
            manifest=prepare(data,train=384,evaluation=8)
            manifest.update(model_profile=args.model_profile,tokenizer_sha256=sha(tokenizer_directory(base)/'tokenizer.json'),evaluation_batch=1)
            (data/'data-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        assert json.loads((data/'data-manifest.json').read_text())['protocol_id']=='mind-pointer-feasibility-v1'
    common=[sys.executable,str(Path(__file__).with_name('train_mind.py')),'--model-profile',args.model_profile,
        '--base',str(base),'--source-manifest',str(source),'--source-description',str(description),
        '--data',str(data),'--batch','1','--accumulation','4','--gradient-checkpointing','--checkpoint-steps','10']
    if args.load_in_4bit:common.append('--load-in-4bit')
    if not args.resume_checkpoint:
        probe=work/(args.output_name+'-probe')
        assert not probe.exists(), 'An earlier probe exists; inspect it and select a fresh output-name.'
        subprocess.run(common+['--output',str(probe),'--steps','2','--probe-only','--max-minutes','10'],check=True)
        evidence=json.loads((probe/'gradient-evidence.json').read_text())
        assert all(evidence[key]>0 for key in ('lora','decision','pointer'))
    command=common+['--output',str(output),'--steps',str(args.steps),'--max-minutes',str(args.max_minutes)]
    if args.resume_checkpoint:
        command+=['--resume-checkpoint',str(args.resume_checkpoint),'--baseline-run',str(args.baseline_run)]
    # Keep the Jupyter execution active; an API timeout can reattach to the same
    # execution ID. Detached processes do not establish runtime liveness.
    subprocess.run(command,check=True)
    summary=json.loads((output/'summary.json').read_text())
    assert summary['reload_verified']
    print('MIND_COLAB_COMPLETE_RETRIEVE_PRIVATE_RUN',str(output),flush=True)


if __name__=='__main__':main()
