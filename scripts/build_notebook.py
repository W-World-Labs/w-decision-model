"""Generate the Colab notebook from the maintained Python entrypoints."""
import json
import argparse
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('--pilot', action='store_true')
sizes = parser.add_mutually_exclusive_group()
sizes.add_argument('--mind', action='store_true', help='Mind Qwen3.5-4B test on the owned local GPU; no Colab')
sizes.add_argument('--mind-colab', action='store_true', help='Authorized Mind Qwen3.5-4B run on a Colab GPU')
sizes.add_argument('--large', action='store_true', help='27B pilot on G4')
sizes.add_argument('--tetris', action='store_true', help='9B screenshot Tetris pilot on G4')
sizes.add_argument('--fourb', action='store_true', help='4B pilot on G4')
sizes.add_argument('--multitask', action='store_true', help='4B mixed decision distillation on G4')
sizes.add_argument('--governance-full', action='store_true', help='Full 0.8B governance comparison')
sizes.add_argument('--governance', action='store_true', help='0.8B governance decision pilot')
args = parser.parse_args()

def isolated_training(source):
    if 'from mind_decision import' not in source:return source
    return 'import os, subprocess\nsubprocess.run(["/content/mind-env/bin/python", "-c", '+repr(source)+'], env={**os.environ, "PYTHONPATH": "/content/w-decision-model/scripts", "PATH": "/content/mind-env/bin:"+os.environ["PATH"]}, check=True)\n'

if args.mind_colab:
    root=Path(__file__).resolve().parents[1]
    sources=[
        ('markdown','# W-Decision / Mind 4B — authorized Colab training\nSelect G4/L4 if available, or T4 with the explicit 4-bit recipe below. Upload the reviewed source checkout to `/content/w-decision-model` first; never place repository credentials in this notebook. This runs the maintained joint decision/pointer/generation trainer. Default data are synthetic engineering diagnostics, not real-world quality evidence. Source, data, model, optimizer and progress artifacts stay private. See `docs/training/colab.md` for recovery and research references.'),
        ('code','from pathlib import Path\nimport subprocess, sys, shutil\nROOT = Path("/content/w-decision-model")\nWORK = Path("/content/w-decision-private")\nENV = Path("/content/mind-env")\nassert (ROOT / "scripts/run_mind_colab.py").is_file()\nif not shutil.which("uv"):\n    subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=True)\nsubprocess.run([sys.executable, str(ROOT / "scripts/setup_mind.py"), "--model-profile", "test", "--venv", str(ENV)], check=True)\n'),
        ('markdown','Run this cell synchronously. The kernel remains active during actual training. Reattach to an existing execution after a transient connection error; do not launch the same run twice. The service may still reclaim the VM. Retrieve complete checkpoint directories and the original baseline run outside the VM after each save.'),
        ('code','DATA = None  # Set to an existing reviewed data directory for a real-data run.\nLOAD_IN_4BIT = True  # Required for T4; False selects native BF16 on G4/L4.\ncommand = [str(ENV / "bin/python"), str(ROOT / "scripts/run_mind_colab.py"), "--work", str(WORK), "--steps", "60", "--max-minutes", "30"]\ncommand += ["--data", str(DATA)] if DATA else ["--synthetic-diagnostic"]\nif LOAD_IN_4BIT: command.append("--load-in-4bit")\nsubprocess.run(command, check=True)\n'),
        ('code','import json\nprint(json.loads((WORK / "train/training.json").read_text()))\nprint(json.loads((WORK / "train/reload-verification.json").read_text()))\n'),
    ]
    cells=[]
    for i,(kind,source) in enumerate(sources):
        cell=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True),id=f'mind-colab-{i}')
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    notebook=dict(nbformat=4,nbformat_minor=5,metadata={'accelerator':'GPU','colab':{'gpuType':'T4'},'kernelspec':{'name':'python3','display_name':'Python 3'}},cells=cells)
    (root/'notebooks/mind_4b_colab.ipynb').write_text(json.dumps(notebook,indent=2))
    raise SystemExit(0)
if args.mind:
    root = Path(__file__).resolve().parents[1]
    sources = [
        ('markdown', '# Mind Qwen3.5-4B test — local one-step flow check\nRun with the project training virtualenv on the owned GPU. For explicitly authorized cloud training use mind_4b_colab.ipynb. This freezes synthetic exact-span diagnostics, checks one optimizer step and finite decision/pointer/generation gradients without releasing model weights. Use the bounded mind_loop.py entrypoint for original baselines, independent evaluations and verified archival. These are engineering diagnostics, not MyWorld semantic gold scores. Register the run and verify GPU availability first.'),
        ('code', 'from pathlib import Path\nimport subprocess, sys\nROOT = Path.cwd()\nif ROOT.name == "notebooks": ROOT = ROOT.parent\nassert (ROOT / "scripts/train_mind.py").is_file()\nBASE = Path("/private/models/Qwen/Qwen3.5-4B")\nSOURCE = Path("/private/models/Qwen3.5-4B-verified.json")\nDATA = ROOT / "artifacts/mind-local-data"\nOUTPUT = ROOT / "artifacts/mind-local-run"\n'),
        ('code', 'subprocess.run([sys.executable, str(ROOT / "scripts/mind_data.py"), "--output", str(DATA)], check=True)\n'),
        ('code', 'command = [sys.executable, str(ROOT / "scripts/train_mind.py"), "--model-profile", "test", "--base", str(BASE), "--source-manifest", str(SOURCE), "--data", str(DATA), "--output", str(OUTPUT), "--steps", "1", "--probe-only", "--local-weights-until-pass", "--batch", "4", "--accumulation", "2", "--max-minutes", "20"]\n# Owned/local outputs and snapshots remain local. No Drive upload is performed.\nsubprocess.run(command, check=True)\n'),
        ('code', 'import json\nprint(json.loads((OUTPUT / "training.json").read_text()))\nprint(json.loads((OUTPUT / "gradient-evidence.json").read_text()))\n'),
    ]
    cells = []
    for i, (kind, source) in enumerate(sources):
        c = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True), id=f'mind-{i}')
        if kind == 'code': c.update(execution_count=None, outputs=[])
        cells.append(c)
    nb = dict(nbformat=4, nbformat_minor=5, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Mind local GPU'}}, cells=cells)
    (root/'notebooks/mind_4b_local.ipynb').write_text(json.dumps(nb, indent=2))
    raise SystemExit(0)
if args.governance_full:
    root = Path(__file__).resolve().parents[1]
    cells = []
    def add_full(kind, source):
        entry = {'cell_type': kind, 'metadata': {}, 'source': source.splitlines(keepends=True), 'id': f'full-{len(cells)}'}
        if kind == 'code': entry.update(execution_count=None, outputs=[])
        cells.append(entry)
    add_full('markdown', '# Complete selected governance datasets: 0.8B comparison\nPrepare and audit the complete dataset using prepare_governance_full.py, then upload it to /content/governance-data. Prompt selection uses dev only. Register the G4 runtime before allocation. Retain this environment for short-term follow-up experiments. No capped diagnostic is a full result.')
    add_full('code', (root/'scripts/setup_colab.py').read_text())
    add_full('markdown', 'The next cell writes the maintained entrypoints.')
    code = 'from pathlib import Path\nimport subprocess\n'
    for name in ('governance_common.py', 'benchmark_governance.py', 'train_governance_full.py', 'summarize_governance_full.py', 'select_governance_prompts.py', 'run_governance_full.py'):
        code += f'Path("/content/{name}").write_text({(root/"scripts"/name).read_text()!r})\n'
    add_full('code', code)
    add_full('markdown', 'Freeze prompts on dev before full testing. The paths below match the audited archive and dev-selected prompt artifacts. Set batch sizes from measured throughput and long-input checks, not memory occupancy. Both original output tracks must finish before training.')
    add_full('code', 'data = "/content/frozen-data"\ndemos = "/content/prompt-probe/frozen-demonstrations.json"\nassert Path(demos).is_file(), "Run select_governance_prompts.py prepare and freeze first."\neval_batch = 8\ntrain_batch = 8\naccumulation = 4\n')
    add_full('code', 'command = ["python", "/content/run_governance_full.py", "--data", data, "--probe", str(Path(demos).parent), "--output", "/content/comparison-run", "--train-batch", str(train_batch), "--accumulation", str(accumulation), "--eval-batch", str(eval_batch), "--model-repo", "YOUR_NAMESPACE/w-decision-qwen3.5-0.8b-governance-full-20261022"]\n# Add --no-gradient-checkpointing only if that configuration passed throughput and longest-input checks.\nsubprocess.run(command, check=True)\n')
    add_full('markdown', 'The maintained runner performs all full baselines, complete training, fresh-load evaluations, dev performance repetitions, and private archival. Restore consistent evaluation backups and optimizer/coverage checkpoints after a runtime interruption, then rerun with identical settings. Never report an interrupted epoch as full training.')
    nb = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {'accelerator': 'GPU', 'colab': {'gpuType': 'G4'}, 'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}, 'cells': cells}
    (root/'notebooks/legacy/decision_governance_full_g4.ipynb').write_text(json.dumps(nb, indent=2))
    raise SystemExit(0)
if args.governance:
    root=Path(__file__).resolve().parents[1]
    cells=[]
    def add_governance(kind,source):
        c={'cell_type':kind,'metadata':{},'source':source.splitlines(keepends=True),'id':f'governance-{len(cells)}'}
        if kind=='code':c.update(execution_count=None,outputs=[])
        cells.append(c)
    add_governance('markdown','# 0.8B governance decision pilot\nPrepare scripts/prepare_governance.py data locally and upload governance-data.tar.gz. Three balanced diagnostics; not joint generation training. Register runtime before allocation and recover artifacts before stopping.')
    add_governance('code',(root/'scripts/setup_colab.py').read_text())
    add_governance('markdown','Continue after setup completes.')
    code='import os,subprocess,tarfile\nfrom pathlib import Path\n'
    for name in ('train_pilot.py','verify_saved.py'):
        code+=f'Path("/content/{name}").write_text({(root/"scripts"/name).read_text()!r})\n'
    code+='with tarfile.open("/content/governance-data.tar.gz") as f: f.extractall("/content/governance-data",filter="data")\n'
    code+='os.environ.update(DECISION_DATA="/content/governance-data",DECISION_OUTPUT="/content/governance-run",DECISION_BASE="unsloth/Qwen3.5-0.8B",DECISION_STEPS="180",DECISION_BATCH="8",DECISION_ACCUMULATION="4",DECISION_PROBE_FROM_DATA="1")\n'
    code+='subprocess.run(["python","/content/train_pilot.py"],check=True,timeout=2400)\nsubprocess.run(["python","/content/verify_saved.py"],check=True,timeout=300)\n'
    add_governance('code',code)
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'accelerator':'GPU','colab':{'gpuType':'G4'},'kernelspec':{'name':'python3','display_name':'Python 3'}},'cells':cells}
    (root/'notebooks/legacy/decision_governance_small_g4.ipynb').write_text(json.dumps(nb,indent=2))
    raise SystemExit(0)
if args.multitask:
    root = Path(__file__).resolve().parents[1]
    cells=[]
    def cell(kind,source):
        c={'cell_type':kind,'metadata':{},'source':source.splitlines(keepends=True),'id':f'multitask-{len(cells)}'}
        if kind=='code':c.update(execution_count=None,outputs=[])
        cells.append(c)
    cell('markdown','# 4B mixed decision distillation — G4\n27B StartLux reference teacher; existing 4B student. Private non-commercial research. Upload decision-4b-adapter.tar.gz, decision-text-data.tar.gz, tetris-optimization-data.tar.gz and tetris-data.tar.gz first. These are diagnostic subsets, not a Decision Index score. Teacher errors retain original labels.\n')
    cell('code',(root/'scripts/setup_colab.py').read_text())
    cell('markdown','Continue after setup completes. The teacher uses a separate Transformers environment; stop it before student training.')
    source='from pathlib import Path\nimport tarfile,subprocess,os\n'
    for name in ('setup_teacher.sh','distill_teacher.py','train_multitask.py','train_tetris.py','train_pilot.py','tetris_game.py','prepare_tetris_optimization.py','verify_multitask.py','benchmark_checkpointing.py'):
        source+=f'Path("/content/{name}").write_text({(root/"scripts"/name).read_text()!r})\n'
    source+='for archive,destination in [("decision-4b-adapter","student-4b-adapter"),("decision-text-data","text-data"),("tetris-optimization-data","optimization-data"),("tetris-data","tetris-data")]:\n    with tarfile.open(f"/content/{archive}.tar.gz") as f: f.extractall(f"/content/{destination}",filter="data")\n'
    cell('code',source)
    cell('code','subprocess.run(["bash","/content/setup_teacher.sh"],check=True,timeout=1200)\nsubprocess.run(["/content/teacher-env/bin/python","/content/distill_teacher.py"],check=True,timeout=1800)\n')
    cell('markdown','Inspect teacher-distillation/stats.json. Training tests microbatches 8,16,32 at fixed effective batch 64 and discards timing updates. Candidate selection uses development data only; text test is the existing diagnostic subset, visual tests use new fixed seeds.')
    cell('code','subprocess.run(["python","/content/train_multitask.py"],check=True,timeout=3600,env={**os.environ,"DECISION_STEPS":"109"})\nsubprocess.run(["python","/content/verify_multitask.py"],check=True,timeout=300)\n')
    cell('markdown','Optional performance-only test, after all training and reload checks finish: compare checkpointing off on the identical 384 training records. Probe weights are discarded.')
    cell('code','subprocess.run(["python","/content/benchmark_checkpointing.py"],check=True,timeout=300)\n')
    cell('code','import json\nprobe_env={**os.environ,"DECISION_PROBE_BATCH":"4"}\nsubprocess.run(["python","/content/benchmark_checkpointing.py"],check=True,timeout=300,env=probe_env)\nif json.loads(Path("/content/multitask-run/checkpointing-comparison.json").read_text())["status"]=="completed":\n    subprocess.run(["python","/content/benchmark_checkpointing.py"],check=True,timeout=180,env={**probe_env,"DECISION_STRESS_FULL":"1"})\n')
    cell('markdown','Recover /content/multitask-run, /content/teacher-distillation and /content/optimization-data (includes on-policy images) before stopping the runtime. Keep raw outputs private. A runtime watchdog is still needed when unattended.')
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'accelerator':'GPU','colab':{'gpuType':'G4'},'kernelspec':{'name':'python3','display_name':'Python 3'}},'cells':cells}
    (root/'notebooks/legacy/decision_4b_multitask_g4.ipynb').write_text(json.dumps(nb,indent=2))
    raise SystemExit(0)
if args.tetris:
    root = Path(__file__).resolve().parents[1]
    cells = []
    def cell(kind, source):
        source = isolated_training(source) if kind == 'code' else source
        entry = {'cell_type':kind,'metadata':{},'source':source.splitlines(keepends=True),'id':f'tetris-{len(cells)}'}
        if kind == 'code': entry.update(execution_count=None,outputs=[])
        cells.append(entry)
    cell('markdown', '# 9B screenshot Tetris pilot — G4\n120 steps, frozen vision tower, language LoRA and decision head. Synthetic heuristic imitation; not a standard benchmark. Run setup, restart kernel, then continue. Upload tetris-data.tar.gz generated by scripts/tetris_game.py to /content first.\n')
    cell('code', (root/'scripts/setup_colab.py').read_text())
    cell('markdown', 'Continue with the isolated training environment.')
    cell('code', 'from pathlib import Path\nimport tarfile\nwith tarfile.open("/content/tetris-data.tar.gz") as archive:\n    archive.extractall("/content/tetris-data", filter="data")\n' + 'Path("/content/tetris_game.py").write_text(' + repr((root/'scripts/tetris_game.py').read_text()) + ')\n')
    cell('code', (root/'scripts/train_tetris.py').read_text())
    cell('markdown', 'Restart kernel, rerun the training cell after setting DECISION_VERIFY=1 to verify saved model reload. Recover /content/tetris-9b-run before stopping the runtime.')
    cell('code', 'import os\nos.environ["DECISION_VERIFY"] = "1"\n')
    cell('markdown', 'Optional development-only internal diagnostics: after training, run the next cell to compare LoRA layer interventions and controlled linear board probes. This is not a separately trained head-only baseline. Restart the kernel first if memory is limited.')
    cell('code', 'import os\nos.environ["DECISION_ADAPTER"] = "/content/tetris-9b-run/adapter"\n' + (root/'scripts/probe_tetris.py').read_text())
    nb = {'nbformat':4,'nbformat_minor':5,'metadata':{'accelerator':'GPU','colab':{'gpuType':'G4'},'kernelspec':{'name':'python3','display_name':'Python 3'}},'cells':cells}
    (root/'notebooks/legacy/decision_9b_tetris_g4.ipynb').write_text(json.dumps(nb,indent=2))
    raise SystemExit(0)
args.pilot = args.pilot or args.large or args.fourb
output = '/content/4b-pilot-run' if args.fourb else '/content/27b-pilot-run' if args.large else '/content/small-pilot-run' if args.pilot else '/content/decision-run'
root = Path(__file__).resolve().parents[1]
cells = []
def add(kind, source):
    source = isolated_training(source) if kind == 'code' else source
    cell = {'cell_type': kind, 'metadata': {}, 'source': source.splitlines(keepends=True)}
    if kind == 'code':
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)
add('markdown', '# W Decision Model — L4 smoke experiment\nSelect an L4 GPU runtime. Run installation, restart the kernel, then run training. This is a 60-step experiment on public typed-decisions data, not a production model. Outputs remain under `/content/decision-run`; download before disconnecting.\n\nUses the project MIT Transformers/PEFT adapter and original Apache-2.0 Clef head. Upload the reviewed checkout to `/content/w-decision-model` before setup.')
add('code', (root/'scripts/setup_colab.py').read_text())
add('markdown', 'The training runs in an isolated subprocess. Do not rerun training into an existing output directory.')
if args.pilot:
    cells[0]['source'] = [f"# W Decision Model — {'4B / G4' if args.fourb else '27B / G4' if args.large else '0.8B / L4'} multi-domain pilot\n",
        '200 steps; six sources. These fixed diagnostic subsets are not a full Decision Index score.\n',
        'Prepare data locally with scripts/prepare_pilot.py and upload its four JSONL files and data-manifest.json to /content/pilot-data. Install, restart, then train.\n']
    settings = f"import os\nos.environ['DECISION_OUTPUT'] = '{output}'\nos.environ['DECISION_DATA'] = '/content/pilot-data'\n"
    if args.large:
        settings += "os.environ['DECISION_BASE'] = 'unsloth/Qwen3.5-27B'\nos.environ['DECISION_REVISION'] = '68443620da0c3847c1ba5042b5dcf1e78c42bfba'\nos.environ['DECISION_BATCH'] = '4'\nos.environ['DECISION_ACCUMULATION'] = '4'\n"
    if args.fourb:
        settings += "os.environ['DECISION_BASE'] = 'unsloth/Qwen3.5-4B'\nos.environ['DECISION_REVISION'] = '3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636'\nos.environ['DECISION_BATCH'] = '8'\nos.environ['DECISION_ACCUMULATION'] = '2'\n"
    add('code', settings)
add('code', (root/('scripts/train_pilot.py' if args.pilot else 'scripts/train.py')).read_text())
add('markdown', 'Optional: restart the kernel and run this cell to verify that the saved adapter and decision head reload correctly.')
verify = (root/'scripts/verify_saved.py').read_text()
if args.pilot:
    verify = f"import os\nos.environ['DECISION_OUTPUT'] = '{output}'\n" + verify
add('code', verify)
add('code', f"import shutil\nfrom google.colab import files\nshutil.make_archive('{output}', 'zip', '{output}')\nfiles.download('{output}.zip')\n")
nb = {'nbformat':4, 'nbformat_minor':5, 'metadata':{'accelerator':'GPU','colab':{'gpuType':'L4'},'kernelspec':{'name':'python3','display_name':'Python 3'}}, 'cells':cells}
if args.large or args.fourb:
    nb['metadata']['colab']['gpuType'] = 'G4'
for i,c in enumerate(cells): c['id']=f'decision-{i}'
name = 'decision_4b_g4' if args.fourb else 'decision_27b_g4' if args.large else 'decision_small_l4' if args.pilot else 'decision_l4'
(root/f'notebooks/legacy/{name}.ipynb').write_text(json.dumps(nb, indent=2))
