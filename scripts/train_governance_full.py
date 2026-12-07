"""One complete source pass with shared LoRA, causal generation, and a Clef head.

Each source window contributes both losses. Checkpoints retain optimizer state;
--probe-steps is throughput-only and must never be represented as a full epoch.
"""
import os
import argparse
import hashlib
import json
from pathlib import Path
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi
from types import SimpleNamespace

from mind_decision import DecisionModel, DecisionTrainer
from mind_decision import DecisionCollator, LengthGroupedSampler, no_cudnn_attention
import numpy as np
import torch
from transformers import Trainer, TrainingArguments, TrainerCallback, set_seed
from governance_common import BASE, REVISION, MAX_LENGTH, Records, compact, prompt, generation_output


class IndexedRecords(Records):
    def __getitem__(self, i):
        return {**super().__getitem__(i), '_source_index': i}


class JointCollator:
    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = getattr(processor, 'tokenizer', processor)
        self.shim = SimpleNamespace(is_clef=True, decision_config={'max_len': MAX_LENGTH})
        self.decision = DecisionCollator(self.tokenizer.pad_token_id, tokenizer=processor,
                                       max_len=MAX_LENGTH, permute_fields=False)

    def __call__(self, rows):
        items, report = DecisionModel.build_dataset(rows, self.processor, self.shim)
        assert len(items) == len(rows) and not report['skipped'] and not report['truncated'], report
        ids, labels = [], []
        for r in rows:
            prefix = self.tokenizer(prompt(r, self.tokenizer), add_special_tokens=False)['input_ids']
            # Explicit assistant terminator, not padding or a user turn.
            target = self.tokenizer(compact(generation_output(r)) + self.tokenizer.eos_token,
                                    add_special_tokens=False)['input_ids']
            tokens = prefix + target
            assert len(tokens) <= MAX_LENGTH, (r['id'], len(tokens))
            ids.append(tokens)
            labels.append([-100] * len(prefix) + target)
        width = max(map(len, ids))
        # Left-pad complete sequences so all answers end at the same position.
        # Retain the preceding position needed to predict the first answer token.
        # This is the same answer-only objective without a prompt-length vocab matrix.
        keep = max(sum(v != -100 for v in x) for x in labels) + 1
        generation = dict(
            input_ids=torch.tensor([[self.tokenizer.pad_token_id] * (width-len(x)) + x for x in ids]),
            attention_mask=torch.tensor([[0]*(width-len(x)) + [1]*len(x) for x in ids]),
            labels=torch.tensor([[-100] * (width-len(x)) + x for x in labels])[:, -keep:],
            logits_to_keep=keep)
        return dict(decision=self.decision(items), generation=generation,
                    source_indices=[r['_source_index'] for r in rows])


class JointTrainer(DecisionTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.coverage = np.zeros(len(self.train_dataset), dtype=np.uint16)
        self.component_sums = [0., 0., 0]

    def _get_train_sampler(self, train_dataset=None):
        dataset = self.train_dataset if train_dataset is None else train_dataset
        # Byte length is an inexpensive bucket estimate; actual tokenization never truncates.
        offsets = dataset.offsets
        lengths = [offsets[i+1]-offsets[i] for i in range(len(offsets)-1)]
        lengths.append(dataset.path.stat().st_size-offsets[-1])
        return LengthGroupedSampler(lengths, self.args.train_batch_size, self.args.seed)

    def train(self, *args, **kwargs):
        # Avoid the parent pre-scanning and encoding millions of records in memory.
        return Trainer.train(self, *args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        indexes = np.asarray(inputs.pop('source_indices'))
        self.coverage[indexes] += 1
        decision_loss = super().compute_loss(model, inputs['decision'])
        with no_cudnn_attention():
            generation = model.encoder(**inputs['generation'], use_cache=False)
        loss = 0.5 * decision_loss + 0.5 * generation.loss
        assert torch.isfinite(loss), 'Non-finite joint loss'
        self.component_sums[0] += float(decision_loss.detach())
        self.component_sums[1] += float(generation.loss.detach())
        self.component_sums[2] += 1
        return (loss, generation) if return_outputs else loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--load-in-4bit', action='store_true', help='Otherwise use BF16 weights; benchmark precision explicitly.')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--accumulation', type=int, default=4)
    p.add_argument('--no-gradient-checkpointing', action='store_true', help='Use more activation memory to avoid recomputation/offloading; stress-test before full training.')
    p.add_argument('--probe-steps', type=int, default=0)
    p.add_argument('--backup-repo', help='Existing private dataset repo for resumable checkpoints.')
    p.add_argument('--backup-prefix', default='2026-10-21-governance-full/checkpoints/latest')
    p.add_argument('--resume', type=Path)
    args = p.parse_args()
    set_seed(3407)
    args.output.mkdir(parents=True, exist_ok=bool(args.resume))
    manifest = json.loads((args.data/'data-manifest.json').read_text())
    assert manifest['group_overlap_count'] == 0
    actual_hash = hashlib.file_digest((args.data/'train.jsonl').open('rb'),'sha256').hexdigest()
    assert actual_hash == manifest['sha256']['train']
    dataset = IndexedRecords(args.data/'train.jsonl')
    model, processor = DecisionModel.from_pretrained(model_name=str(args.resume) if args.resume else BASE,
        **({} if args.resume else {'revision': REVISION}), max_seq_length=MAX_LENGTH, load_in_4bit=args.load_in_4bit, dtype=torch.bfloat16)
    if not args.resume:
        model = DecisionModel.get_peft_model(model,r=32,lora_alpha=32,lora_dropout=0,
            use_gradient_checkpointing=False if args.no_gradient_checkpointing else True,random_state=3407)
    if args.no_gradient_checkpointing:
        model.encoder.gradient_checkpointing_disable()
    (args.output/'environment.txt').write_bytes(subprocess.check_output(['uv','pip','freeze','--python',os.sys.executable]))
    started = time.time()
    previous_seconds = json.loads((args.resume/'run_accounting.json').read_text())['persisted_training_seconds'] if args.resume else 0.
    step_ends = []
    uploads = ThreadPoolExecutor(max_workers=1) if args.backup_repo else None
    pending_upload = None
    if uploads:
        assert HfApi().repo_info(args.backup_repo, repo_type='dataset').private, 'Checkpoint storage must be private.'
    def backup(checkpoint):
        for attempt in range(3):
            try:
                commit = HfApi().upload_folder(repo_id=args.backup_repo, repo_type='dataset', folder_path=checkpoint, path_in_repo=args.backup_prefix, commit_message='Save resumable governance checkpoint '+checkpoint.name)
                with (args.output/'backup-commits.jsonl').open('a') as f:
                    f.write(json.dumps({'checkpoint':checkpoint.name,'revision':commit.oid})+'\n')
                return
            except Exception:
                if attempt==2:raise
                time.sleep(20)

    class Progress(TrainerCallback):
        def on_step_end(self, arguments, state, control, **kwargs):
            torch.cuda.synchronize()
            step_ends.append(time.time())
        def on_log(self, arguments, state, control, logs=None, **kwargs):
            report = dict(step=state.global_step, epoch=state.epoch, logs=logs, elapsed_seconds=time.time()-started,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
                distinct_records_this_process=int(np.count_nonzero(trainer.coverage)),
                total_records=len(dataset), loss_sums=trainer.component_sums)
            with (args.output/'progress.jsonl').open('a') as f:
                f.write(json.dumps(report)+'\n')
        def on_save(self, arguments, state, control, **kwargs):
            nonlocal pending_upload
            checkpoint = args.output/'checkpoints'/f'checkpoint-{state.global_step}'
            np.save(checkpoint/'coverage.npy',trainer.coverage)
            (checkpoint/'run_accounting.json').write_text(json.dumps({
                'persisted_training_seconds':previous_seconds+time.time()-started,
                'scope':'Checkpointed training wall time; excludes model loads and discarded work after an interrupted checkpoint.'})+'\n')
            if uploads:
                if pending_upload is not None:pending_upload.result()
                pending_upload = uploads.submit(backup, checkpoint)

    trainer = JointTrainer(model=model, processing_class=processor, train_dataset=dataset,
        data_collator=JointCollator(processor), callbacks=[Progress()],
        args=TrainingArguments(output_dir=str(args.output/'checkpoints'),
            per_device_train_batch_size=args.batch,gradient_accumulation_steps=args.accumulation,
            num_train_epochs=1,max_steps=args.probe_steps if args.probe_steps else -1,
            learning_rate=2e-4,warmup_ratio=.03,lr_scheduler_type='cosine',weight_decay=.01,
            bf16=True,fp16=False,logging_steps=10,save_steps=max(1,16000//(args.batch*args.accumulation)),save_total_limit=2,
            dataloader_num_workers=0,dataloader_drop_last=False,report_to='none',seed=3407))
    if args.resume:
        assert (args.resume/'coverage.npy').exists(), 'Resume needs its matching sample-coverage checkpoint.'
        trainer.coverage = np.load(args.resume/'coverage.npy')
        assert len(trainer.coverage) == len(dataset)
    result = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    if pending_upload is not None:pending_upload.result()
    if uploads:uploads.shutdown()
    summary = dict(metrics=result.metrics,records=len(dataset),records_seen=int(np.count_nonzero(trainer.coverage)),
        persisted_training_seconds=previous_seconds+time.time()-started,
        training_time_scope='Includes checkpoint waits across restored processes; excludes model loads and discarded work after the last durable checkpoint. Trainer metrics.train_runtime is this process only.',
        visits=int(trainer.coverage.sum()),probe_only=bool(args.probe_steps),
        base=BASE,revision=REVISION,train_sha256=actual_hash,loss_weights={'decision':.5,'generation':.5},generation_loss='Answer positions only; full causal input retained; left padded logits_to_keep equals longest target plus one.',
        batch=args.batch,accumulation=args.accumulation,load_in_4bit=args.load_in_4bit,gradient_checkpointing=not args.no_gradient_checkpointing,gpu=torch.cuda.get_device_name(0),
        checkpoint_steps=max(1,16000//(args.batch*args.accumulation)),
        peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
        component_loss_sums=trainer.component_sums,step_end_unix=step_ends,
        timing_note='Differences between successive step ends include data preparation; discard first three probe steps for compilation/warmup.')
    (args.output/'training.json').write_text(json.dumps(summary,indent=2)+'\n')
    np.save(args.output/'coverage.npy',trainer.coverage)
    if not args.probe_steps:
        assert summary['records_seen'] == len(dataset), 'Incomplete full-epoch coverage'
        model.save_pretrained(str(args.output/'adapter'))
    print('PROBE_OK' if args.probe_steps else 'FULL_TRAINING_OK', flush=True)


if __name__ == '__main__':
    main()
