"""Small Clef-head decision experiment; run in a fresh GPU process."""
import os
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '30')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '60')
import hashlib
import json
from pathlib import Path
import subprocess
import time

from mind_decision import DecisionModel, DecisionTrainer, is_bfloat16_supported
import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import TrainingArguments, set_seed


def state_key(row):
    state = row['state']
    if not isinstance(state, str):
        state = json.dumps(state, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(state.strip().encode()).hexdigest()


def main():
    seed = 3407
    set_seed(seed)
    out = Path(os.environ.get('DECISION_OUTPUT', '/content/decision-run'))
    out.mkdir(parents=True, exist_ok=False)
    model_id = os.environ.get('DECISION_BASE', 'unsloth/Qwen3.5-4B')
    steps = int(os.environ.get('DECISION_STEPS', '60'))
    api = HfApi()
    model_revision = api.model_info(model_id).sha
    dataset_id = 'LocalLLaMA/typed-decisions'
    dataset_revision = api.dataset_info(dataset_id).sha
    gpu = torch.cuda.get_device_name(0)
    print('GPU:', gpu, flush=True)
    model, tokenizer = DecisionModel.from_pretrained(
        model_name=model_id, revision=model_revision, max_seq_length=2048,
        load_in_4bit=True)
    model = DecisionModel.get_peft_model(
        model, r=16, lora_alpha=16, lora_dropout=0,
        use_gradient_checkpointing=True, random_state=seed)
    raw_train = load_dataset(dataset_id, 'all', split='train', revision=dataset_revision)
    raw_test = load_dataset(dataset_id, 'all', split='test', revision=dataset_revision)
    # Split whole states before tokenization, preventing related questions leaking.
    test_keys = {state_key(row) for row in raw_test}
    rows = [row for row in raw_train if state_key(row) not in test_keys]
    calibration_keys = {state_key(row) for row in rows if int(state_key(row)[:8], 16) % 10 == 0}
    partitions = {
        'train': [row for row in rows if state_key(row) not in calibration_keys],
        'calibration': [row for row in rows if state_key(row) in calibration_keys],
        'test': list(raw_test),
    }
    items, reports = {}, {}
    for name, records in partitions.items():
        items[name], reports[name] = DecisionModel.build_dataset(records, tokenizer, model)
        if not items[name] or reports[name]['skipped']:
            raise ValueError(f'{name}: invalid/empty dataset: {reports[name]}')
    manifest = {'base_model': model_id, 'base_revision': model_revision,
                'dataset': dataset_id, 'dataset_revision': dataset_revision,
                'steps': steps, 'seed': seed, 'gpu': gpu, 'reports': reports,
                'rows': {k: len(v) for k, v in partitions.items()},
                'removed_train_test_overlap': len(raw_train)-len(rows)}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (out/'environment.txt').write_bytes(subprocess.check_output(['uv','pip','freeze','--python',os.sys.executable]))
    metrics = {'before': DecisionModel.evaluate(model, tokenizer, items['test'])}
    trainer = DecisionTrainer(
        model=model, processing_class=tokenizer, train_dataset=items['train'],
        args=TrainingArguments(
            output_dir=str(out/'checkpoints'), per_device_train_batch_size=2,
            gradient_accumulation_steps=4, max_steps=steps, warmup_steps=5,
            learning_rate=2e-4, lr_scheduler_type='cosine', weight_decay=0.01,
            bf16=is_bfloat16_supported(), fp16=False,
            logging_steps=5, save_strategy='no', report_to='none', seed=seed))
    started = time.monotonic()
    metrics['training'] = trainer.train().metrics
    metrics['elapsed_seconds'] = time.monotonic()-started
    metrics['after_uncalibrated'] = DecisionModel.evaluate(model, tokenizer, items['test'])
    metrics['calibration'] = DecisionModel.calibrate(model, tokenizer, items['calibration'])
    metrics['after_calibrated'] = DecisionModel.evaluate(model, tokenizer, items['test'])
    metrics['peak_gpu_gib'] = torch.cuda.max_memory_reserved()/1024**3
    model.save_pretrained(str(out/'adapter'))
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2))
    DecisionModel.for_inference(model)
    demo = DecisionModel.predict(model, tokenizer,
        'I was charged twice. Please refund the duplicate payment.',
        {'refund': {'type': 'noul', 'instructions': 'Does the customer request a refund?'}})
    (out/'prediction.json').write_text(json.dumps(demo, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)
    print('TRAINING_OK', flush=True)


if __name__ == '__main__':
    main()
