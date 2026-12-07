"""Install the maintained training stack in an isolated Colab environment."""
import os
import subprocess
import sys
from pathlib import Path

root=Path('/content/w-decision-model')
assert (root/'scripts/setup_mind.py').is_file(),'Upload the reviewed checkout to /content/w-decision-model first.'
subprocess.run([sys.executable,'-m','pip','install','uv'],check=True)
subprocess.run([sys.executable,str(root/'scripts/setup_mind.py'),
    '--venv','/content/mind-env','--model-profile','test'],check=True)
os.environ['PATH']='/content/mind-env/bin:'+os.environ['PATH']
os.environ['PYTHONPATH']=str(root/'scripts')
print('SETUP_OK: subprocesses use /content/mind-env/bin/python; rerun this setup cell after a kernel restart.',flush=True)
