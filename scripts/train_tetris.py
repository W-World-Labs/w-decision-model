"""Bounded screenshot-conditioned DecisionTrainer experiment and closed-loop evaluation."""
import os
import hashlib
import json
from pathlib import Path
import random
import time
from mind_decision import DecisionModel, DecisionTrainer
import torch
from transformers import TrainingArguments, set_seed
from PIL import Image
from tetris_game import STATE, WIDTH, HEIGHT, SHAPES, actions, drop, value, teacher, render, question

DATA = Path(os.environ.get('DECISION_DATA', '/content/tetris-data'))
OUT = Path(os.environ.get('DECISION_OUTPUT', '/content/tetris-9b-run'))


def predict(model, processor, questions, image):
    return DecisionModel.predict(model, processor, STATE, questions, images=[image])['move']


def evaluate(model, processor, rows, stage, blank=False):
    results = []
    for row in rows:
        image = Image.open(DATA/row['image']).convert('RGB')
        if blank: image = Image.new('RGB', image.size, 'white')
        pred = predict(model, processor, row['questions'], image)
        action = row['mapping'][pred['answer']]
        chosen = value(row['board'], row['piece'], action)
        best = value(row['board'], row['piece'], teacher(row['board'], row['piece']))
        results.append({'id':row['id'], 'prediction':pred, 'tie_correct':abs(chosen-best)<1e-6,
                        'regret':best-chosen, 'top_out':chosen < -1e5})
    (OUT/f'{stage}-predictions.json').write_text(json.dumps(results, indent=2))
    return {'n':len(results), 'teacher_tie_accuracy':sum(r['tie_correct'] for r in results)/len(results),
            'top_out_rate':sum(r['top_out'] for r in results)/len(results),
            'mean_heuristic_regret':sum(r['regret'] for r in results)/len(results)}


def play(model, processor, manifest, stage):
    runs = []
    for seed in manifest['rollout_seeds']:
        rng = random.Random(seed); policy_rng = random.Random(seed+999)
        board = [[0]*WIDTH for _ in range(HEIGHT)]; lines = 0; trace = []; frames = []
        for step in range(manifest['max_pieces']):
            piece = rng.choice(list(SHAPES)); image = render(board,piece)
            q,mapping = question(piece,seed*100+step)
            started = time.monotonic()
            if stage == 'teacher': action = teacher(board,piece); pred = None
            elif stage == 'random': action = policy_rng.choice(actions(piece)); pred = None
            else:
                pred = predict(model,processor,q,image); action = mapping[pred['answer']]
            board,cleared,dead = drop(board,piece,action); lines += cleared
            trace.append({'step':step,'piece':piece,'action':action,'prediction':pred,
                          'cleared':cleared,'lines':lines,'dead':dead,'seconds':time.monotonic()-started})
            if seed == manifest['rollout_seeds'][0]: frames.append(image)
            if dead: break
        if frames:
            frames.append(render(board,piece))
            frames[0].save(OUT/f'{stage}-game.gif',save_all=True,append_images=frames[1:],duration=550,loop=0)
        runs.append({'seed':seed,'lines':lines,'pieces_placed':sum(not t['dead'] for t in trace),'trace':trace})
        print(f'{stage} game {seed}: {lines} lines, {runs[-1]["pieces_placed"]} pieces',flush=True)
    (OUT/f'{stage}-games.json').write_text(json.dumps(runs,indent=2))
    return {'episodes':len(runs),'mean_lines':sum(r['lines'] for r in runs)/len(runs),
            'mean_pieces_placed':sum(r['pieces_placed'] for r in runs)/len(runs)}


def main():
    set_seed(3407)
    manifest = json.loads((DATA/'data-manifest.json').read_text())
    rows = {}
    for split in ('train','dev','test'):
        p = DATA/f'{split}.jsonl'
        assert hashlib.sha256(p.read_bytes()).hexdigest() == manifest['sha256'][split]
        rows[split] = [json.loads(line) for line in p.read_text().splitlines()]
    for path, digest in manifest['image_sha256'].items():
        assert hashlib.sha256((DATA/path).read_bytes()).hexdigest() == digest
    verify = os.environ.get('DECISION_VERIFY') == '1'
    if not verify: OUT.mkdir(parents=True,exist_ok=False)
    model,processor = DecisionModel.from_pretrained(
        model_name=str(OUT/'adapter') if verify else 'unsloth/Qwen3.5-9B',
        **({} if verify else {'revision':'005429cee5cb648998cf2b70eebdd83175989c9a'}),
        max_seq_length=4096,load_in_4bit=True)
    assert hasattr(processor,'image_processor'), 'Multimodal processor missing'
    if not verify:
        model = DecisionModel.get_peft_model(model,r=16,lora_alpha=32,lora_dropout=0,
                    use_gradient_checkpointing=True,random_state=3407)
    head_only=os.environ.get('DECISION_HEAD_ONLY')=='1'
    if head_only and not verify:
        model.encoder.requires_grad_(False)
        model.head.requires_grad_(True)
        assert all(n.startswith('head.') for n,p in model.named_parameters() if p.requires_grad)
    DecisionModel.for_inference(model)
    vision_calls = [0]
    visual = next((m for n,m in model.named_modules() if n.endswith('.visual')),None)
    assert visual is not None, 'Vision module missing'
    hook = visual.register_forward_hook(lambda *args: vision_calls.__setitem__(0,vision_calls[0]+1))
    row = rows['test'][0]; image = Image.open(DATA/row['image']).convert('RGB')
    probe = predict(model,processor,row['questions'],image)
    assert vision_calls[0] > 0, 'Vision tower was not executed'
    if verify:
        expected = json.loads((OUT/'probe.json').read_text())
        error = max(abs(probe['probabilities'][k]-p) for k,p in expected['probabilities'].items())
        assert error < .01 and probe['answer']==expected['answer'], error
        (OUT/'reload-check.json').write_text(json.dumps({'passed':True,'max_probability_delta':error,'vision_calls':vision_calls[0]},indent=2))
        print('RELOAD_OK',flush=True); return
    blank = predict(model,processor,row['questions'],Image.new('RGB',image.size,'white'))
    manifest.update(base='unsloth/Qwen3.5-9B',revision='005429cee5cb648998cf2b70eebdd83175989c9a',
        head_only=head_only,steps=120,batch=4,accumulation=2,lora_rank=16,lora_alpha=32,learning_rate=2e-4,
        vision_tower='frozen; only decision head trained' if head_only else 'frozen; language LoRA and decision head trained',gpu=torch.cuda.get_device_name(0),
        baseline='pretrained backbone with untrained decision head; not generative Qwen baseline')
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    metrics={'vision_probe':{'calls':vision_calls[0],'blank_max_probability_delta':max(
        abs(p-blank['probabilities'][k]) for k,p in probe['probabilities'].items())}}
    def save():
        (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics),flush=True)
    metrics['before']=evaluate(model,processor,rows['test'],'before'); save()
    for stage in ('random','teacher','before'):
        metrics[stage+'_games']=play(model,processor,manifest,stage); save()
    train_rows = [{'state':r['state'],'questions':r['questions'],'gold':r['gold'],
                   'images':[Image.open(DATA/r['image']).convert('RGB')]} for r in rows['train']]
    items,report = DecisionModel.build_dataset(train_rows,processor,model)
    assert not report['skipped'] and not report['truncated'], report
    metrics['build_report']=report; save()
    hook.remove()
    trainer = DecisionTrainer(model=model,processing_class=processor,train_dataset=items,
        args=TrainingArguments(output_dir=str(OUT/'checkpoints'),per_device_train_batch_size=4,
            gradient_accumulation_steps=2,max_steps=120,warmup_steps=10,learning_rate=2e-4,
            lr_scheduler_type='cosine',weight_decay=.01,bf16=True,logging_steps=10,
            save_strategy='no',report_to='none',seed=3407))
    if head_only:
        assert all(n.startswith('head.') for n,p in model.named_parameters() if p.requires_grad)
    metrics['training']=trainer.train().metrics
    if head_only:
        assert all(torch.count_nonzero(p)==0 for n,p in model.named_parameters() if 'lora_B' in n)
    model.save_pretrained(str(OUT/'adapter')); save()
    DecisionModel.for_inference(model)
    metrics['after']=evaluate(model,processor,rows['test'],'after'); save()
    metrics['after_blank']=evaluate(model,processor,rows['test'],'after-blank',blank=True); save()
    metrics['dev']=evaluate(model,processor,rows['dev'],'dev'); save()
    metrics['after_games']=play(model,processor,manifest,'after')
    metrics['peak_reserved_gib']=torch.cuda.max_memory_reserved()/1024**3
    (OUT/'probe.json').write_text(json.dumps(predict(model,processor,row['questions'],image),indent=2))
    save(); print('TETRIS_OK',flush=True)


if __name__=='__main__': main()
