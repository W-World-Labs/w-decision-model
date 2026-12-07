"""Install the native Mind training stack in an explicit isolated local venv."""
import argparse
from pathlib import Path
import subprocess
import sys
from mind_models import MODEL_PROFILES,require_training_support

p=argparse.ArgumentParser()
p.add_argument('--venv',type=Path,required=True)
p.add_argument('--model-profile',choices=MODEL_PROFILES,default='main')
args=p.parse_args()
require_training_support(args.model_profile)
env=args.venv.resolve()
if (env/'bin/python').exists():
    subprocess.run([str(env/'bin/python'),'-c',
        'import importlib.util; assert all(importlib.util.find_spec(n) is None for n in ("unsloth","unsloth_zoo")), "Use a fresh environment for the MIT backend."'],check=True)
else:subprocess.run(['uv','venv','--python',sys.executable,str(env)],check=True)
requirements=Path(__file__).parents[1]/'requirements/training.txt'
# Frozen run snapshots keep the same requirements next to the installer.
if not requirements.exists():requirements=Path(__file__).with_name('training-requirements.txt')
subprocess.run(['uv','pip','install','--python',str(env/'bin/python'),'-r',str(requirements)],check=True)
subprocess.run([str(env/'bin/python'),'-c','from mind_decision import DecisionModel, DecisionTrainer; print("MIND_SETUP_OK")'],cwd=Path(__file__).parent,check=True)
