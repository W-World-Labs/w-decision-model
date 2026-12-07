"""Identical records for original prompting, adapted generation, and decision scoring.

Full evaluation has no record cap. --probe-per-task is explicitly a dev-only
performance/prompt experiment and cannot be reported as full test quality.
"""
import os
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

from mind_decision import DecisionModel
from mind_decision import decision_logits, served_temperatures
import torch
from governance_common import BASE, REVISION, MAX_LENGTH, Records, prompt, decode_json, decision_prediction


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', default=BASE)
    p.add_argument('--revision', help='Pinned Hub revision; the default base uses the project revision.')
    p.add_argument('--mode', choices=['generation', 'decision'], default='generation')
    p.add_argument('--output-mode', choices=['decision', 'structured'], default='decision')
    p.add_argument('--split', choices=['dev', 'calibration', 'test'], default='test')
    p.add_argument('--load-in-4bit', action='store_true', help='Otherwise use BF16 weights; benchmark precision explicitly.')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--probe-per-task', type=int, default=0)
    p.add_argument('--demonstrations', type=Path)
    p.add_argument('--prompt-selection', type=Path, help='Dev-frozen per-task explicit_choices flags; never select on test.')
    p.add_argument('--resume', action='store_true', help='Resume a matching saved evaluation; discard only its uncheckpointed prediction tail.')
    p.add_argument('--backup-repo', help='Existing private dataset repo; synchronously archive a consistent evaluation checkpoint every 500 batches.')
    p.add_argument('--backup-prefix', default='2026-10-21-governance-full/evaluations')
    args = p.parse_args()
    if Path(args.model).is_dir():
        args.revision = None  # Local model/config files are hashed below.
    else:
        args.revision = args.revision or (REVISION if args.model == BASE else None)
        assert args.revision, 'A non-default Hub model needs an explicit immutable --revision.'
        assert len(args.revision) == 40 and all(c in '0123456789abcdef' for c in args.revision.lower()), 'Use a commit SHA for --revision.'
    assert args.mode != 'decision' or args.output_mode == 'decision', 'Head does not generate extraction outputs.'
    assert not args.probe_per_task or args.split == 'dev', 'Capped tests are not full benchmarks.'
    args.output.mkdir(parents=True, exist_ok=args.resume)
    assert not (args.output/'run.json').exists(), 'Evaluation already complete.'
    dataset = Records(args.data / (args.split + '.jsonl'))
    demos = json.loads(args.demonstrations.read_text()) if args.demonstrations else {}
    selections=json.loads(args.prompt_selection.read_text()) if args.prompt_selection else {}
    data_hash = hashlib.file_digest((args.data/(args.split+'.jsonl')).open('rb'),'sha256').hexdigest()
    configuration = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k!='resume'}
    identity = dict(arguments=configuration, data_sha256=data_hash, demonstrations=demos)
    identity['prompt_selection']=selections
    identity['implementation_sha256']={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ('benchmark_governance.py','governance_common.py')}
    if Path(args.model).is_dir():
        identity['model_files']={str(p.relative_to(args.model)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
            for p in sorted(Path(args.model).rglob('*')) if p.is_file() and p.suffix in ('.json','.safetensors','.bin')}
    progress_path=args.output/'evaluation-progress.json'
    progress=json.loads(progress_path.read_text()) if args.resume else None
    if progress:assert progress['identity']==identity, 'Data, prompts, model or evaluation parameters changed.'
    api=None
    if args.backup_repo:
        from huggingface_hub import HfApi
        api=HfApi()
        assert api.repo_info(args.backup_repo,repo_type='dataset').private, 'Evaluation backups must be private.'
    def backup():
        if api is None:return
        for attempt in range(3):
            try:
                commit=api.upload_folder(repo_id=args.backup_repo,repo_type='dataset',folder_path=args.output,
                    path_in_repo=args.backup_prefix+'/'+args.output.name,
                    commit_message='Save governance evaluation '+args.output.name)
                print('EVALUATION_BACKUP',commit.oid,flush=True)
                return
            except Exception:
                if attempt==2:raise
                time.sleep(20)
    started = time.perf_counter()
    model, processor = DecisionModel.from_pretrained(model_name=args.model,
        **({'revision': args.revision} if args.revision else {}), max_seq_length=MAX_LENGTH, load_in_4bit=args.load_in_4bit, dtype=torch.bfloat16)
    DecisionModel.for_inference(model)
    tok = getattr(processor, 'tokenizer', processor)
    tok.padding_side = 'left'
    predictor_identity = dict(model=args.model, revision=args.revision,
        model_files=identity.get('model_files'), mode=args.mode, output_mode=args.output_mode,
        load_in_4bit=args.load_in_4bit, batch=args.batch, demonstrations=demos, prompt_selection=selections,
        implementation_sha256=identity['implementation_sha256'], decision_config=model.decision_config,
        backbone_commit=getattr(model.encoder.config, '_commit_hash', None),
        probability_method='served-temperature softmax of decision logits' if args.mode == 'decision' else 'label-only generation',
        gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__)
    # A threshold must belong to the same model, prompts, calibration and execution settings.
    predictor_identity = json.loads(json.dumps(predictor_identity, allow_nan=False))
    if progress:
        assert progress['predictor_identity'] == predictor_identity, 'Resumed predictor or environment changed.'
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    if progress:assert progress['gpu']==torch.cuda.get_device_name(0), 'Resume requires the same GPU type.'

    def infer(rows):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if args.mode == 'decision':
            items, report = DecisionModel.build_dataset(rows, processor, model)
            assert len(items) == len(rows) and not report['skipped'] and not report['truncated'], report
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            logits, _ = decision_logits(model, processor, items, batch_size=len(rows))
            temperatures = served_temperatures(model.decision_config, logits, items)
            assert len(logits) == len(items) == len(temperatures), 'Incomplete decision output.'
            predictions = []
            for item, z, temperature in zip(items, logits, temperatures):
                keys = item['record'].questions[0].option_ids
                predictions.append(decision_prediction(keys, z.tolist(), temperature))
            input_tokens = sum(len(item['input_ids']) for item in items)
            output_tokens = 0
            texts = [None] * len(rows)
            exhausted = [False] * len(rows)
        else:
            texts_in = [prompt(r, tok, demos.get(r['task'], []), decision_only=args.output_mode == 'decision',
                explicit_choices=selections.get(r['task'],{}).get('explicit_choices',True)) for r in rows]
            batch = tok(texts_in, add_special_tokens=False, padding=True, return_tensors='pt').to('cuda')
            assert batch.input_ids.shape[1] < MAX_LENGTH - (2048 if args.output_mode == 'structured' and any(r['task'] == 'pii' for r in rows) else 256), 'Input exceeds explicit context budget.'
            input_tokens = int(batch.attention_mask.sum())
            budget = 128 if args.output_mode == 'decision' else 2048 if any(r['task'] == 'pii' for r in rows) else 256 if any(r['task'] == 'cell_error' for r in rows) else 128
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                generated = model.encoder.generate(**batch, do_sample=False, max_new_tokens=budget,
                    pad_token_id=tok.pad_token_id, use_cache=True)
            new = generated[:, batch.input_ids.shape[1]:]
            texts = tok.batch_decode(new, skip_special_tokens=True)
            predictions = [decode_json(t, r, decision_only=args.output_mode == 'decision') for t, r in zip(texts, rows)]
            eos = model.encoder.generation_config.eos_token_id
            eos = set(eos if isinstance(eos, list) else [eos])
            exhausted = [not any(x in eos for x in seq.tolist()) for seq in new]
            output_tokens = sum(sum(x != tok.pad_token_id for x in seq.tolist()) for seq in new)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        return predictions, texts, exhausted, dict(e2e_seconds=t2-t0, model_and_decode_seconds=t2-t1,
            records=len(rows), input_tokens=input_tokens, output_tokens=output_tokens)

    # Warmup uses dev data, independent of the scored test stream.
    warm = Records(args.data / 'dev.jsonl')
    infer([warm[i] for i in range(min(2, len(warm)))])
    torch.cuda.reset_peak_memory_stats()
    evaluation_started = time.perf_counter()
    selected = Counter(progress['counts']) if progress else Counter()
    vocab = defaultdict(set, {k:set(v) for k,v in progress['vocab'].items()}) if progress else defaultdict(set)
    buffer = []
    buffer_indices = []
    timings = progress['timings'] if progress else []
    previous_wall = progress['evaluation_wall_seconds'] if progress else 0
    load_sessions = (progress['load_sessions'] if progress else []) + [load_seconds]
    next_index = progress['next_index'] if progress else 0
    with (args.output / 'predictions.jsonl').open('r+' if progress else 'w') as f:
        if progress:
            assert (args.output/'predictions.jsonl').stat().st_size >= progress['prediction_offset'], 'Prediction prefix is incomplete.'
            f.seek(progress['prediction_offset']);f.truncate()
        def checkpoint():
            f.flush();os.fsync(f.fileno())
            state=dict(identity=identity,predictor_identity=predictor_identity,gpu=torch.cuda.get_device_name(0),counts=selected,
                vocab={k:sorted(v) for k,v in vocab.items()},timings=timings,next_index=next_index,
                prediction_offset=f.tell(),load_sessions=load_sessions,
                peak_allocated_gib=max(progress.get('peak_allocated_gib',0) if progress else 0,torch.cuda.max_memory_allocated()/1024**3),
                peak_reserved_gib=max(progress.get('peak_reserved_gib',0) if progress else 0,torch.cuda.max_memory_reserved()/1024**3),
                evaluation_wall_seconds=previous_wall+time.perf_counter()-evaluation_started)
            tmp=progress_path.with_suffix('.tmp');tmp.write_text(json.dumps(state)+'\n');tmp.replace(progress_path)
        checkpoint()
        def flush():
            nonlocal next_index
            if not buffer:
                return
            predictions, texts, exhausted, timing = infer(buffer)
            timings.append(timing)
            for r, pred, text, limit in zip(buffer, predictions, texts, exhausted):
                f.write(json.dumps(dict(id=r['id'], unit_id=r.get('unit_id', r['id']), task=r['task'], source_group=r['source_group'],
                    gold=r['output'], prediction=pred, generated_text=text, output_budget_exhausted=limit), ensure_ascii=False, allow_nan=False)+'\n')
            f.flush()
            next_index=buffer_indices[-1]+1
            buffer.clear()
            buffer_indices.clear()
            if len(timings) % 20 == 0:
                checkpoint()
                if len(timings) % 500 == 0:backup()
                print('SCORED', sum(t['records'] for t in timings), 'SECONDS', sum(t['e2e_seconds'] for t in timings), flush=True)
        for index in range(next_index,len(dataset)):
            r=dataset[index]
            if args.probe_per_task and selected[r['task']] >= args.probe_per_task:
                continue
            if buffer and buffer[0]['task'] != r['task']:
                flush()
            selected[r['task']] += 1
            vocab[r['task']].update(r['questions']['decision']['criteria'])
            buffer.append(r)
            buffer_indices.append(index)
            if len(buffer) == args.batch:
                flush()
        flush()
        checkpoint()
    manifest = dict(arguments={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
        load_seconds=load_seconds, load_sessions=load_sessions, evaluation_wall_seconds=previous_wall+time.perf_counter()-evaluation_started, counts=selected, timings=timings, label_vocabulary={k:sorted(v) for k,v in vocab.items()},
        data_sha256=data_hash, predictor_identity=predictor_identity,
        implementation_sha256=identity['implementation_sha256'],
        demonstrations_sha256=hashlib.sha256(json.dumps(demos,sort_keys=True).encode()).hexdigest(),
        prompt_selection_sha256=hashlib.sha256(json.dumps(selections,sort_keys=True).encode()).hexdigest(),
        peak_allocated_gib=max(progress.get('peak_allocated_gib',0) if progress else 0,torch.cuda.max_memory_allocated()/1024**3),
        peak_reserved_gib=max(progress.get('peak_reserved_gib',0) if progress else 0,torch.cuda.max_memory_reserved()/1024**3),
        gpu=torch.cuda.get_device_name(0),
        note='Batch latency is not per-request latency. Decoder-only head supports decision labels, not free-form extraction. Full mode has no sample cap. Resumed timing excludes discarded work after the last checkpoint; cold loads are listed separately.')
    (args.output/'run.json').write_text(json.dumps(manifest,indent=2)+'\n')
    backup()
    print('BENCHMARK_OK', flush=True)


if __name__ == '__main__':
    main()
