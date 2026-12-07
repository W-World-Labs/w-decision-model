"""Workstation relay: stream immutable GPU snapshots into Drive with rclone.

The GPU runner waits for a bounded receipt (15 minutes per stage, one hour for the final archive). Credentials
remain in the workstation's existing rclone config, outside both source trees.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import shutil
import time
from backup_private import stream_snapshot, ssh_args


def copy_run_metadata(source,target):
    """Copy records only. The caller writes readiness after the copy completes."""
    target.mkdir(parents=True,exist_ok=False)
    for name in ('run-identity.json','training.json','summary.json','reload-verification.json','gpu-release.json','progress.jsonl','environment.txt','original-baselines.json','gradient-evidence.json'):
        path=source/name
        if path.is_file():shutil.copyfile(path,target/name)
    return target


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--host',required=True);p.add_argument('--ssh-config',type=Path,required=True)
    p.add_argument('--run',required=True,help='Absolute GPU-host run directory.')
    p.add_argument('--local',type=Path,required=True);p.add_argument('--remote',required=True,help='Authorized rclone destination for this run.')
    p.add_argument('--max-minutes',type=float,default=45)
    args=p.parse_args()
    assert re.fullmatch(r'[a-zA-Z0-9_.-]+',args.host)
    assert args.run.startswith('/private/decision-runs/') and '..' not in PurePosixPath(args.run).parts
    args.local.mkdir(parents=True,exist_ok=True)
    ssh=ssh_args(args.ssh_config,args.host)
    def remote_python(code):
        for attempt in range(3):
            try:
                r=subprocess.run(ssh+['python3','-'],input=code,capture_output=True,text=True,check=True,timeout=30)
                return r.stdout
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
                if attempt==2:raise
                time.sleep(2)
    deadline=time.monotonic()+args.max_minutes*60
    while time.monotonic()<deadline:
        code=f"""from pathlib import Path
import json
r=Path({args.run!r})
print(json.dumps([str(p.parent.relative_to(r)) for p in r.rglob('backup-ready.json') if not (p.parent/'backup-verified.json').exists()] if r.exists() else []))
"""
        pending=json.loads(remote_python(code))
        for rel in sorted(pending,key=lambda x:(x=='.',x)):
            path=PurePosixPath(rel)
            assert not path.is_absolute() and '..' not in path.parts and re.fullmatch(r'[a-zA-Z0-9_./-]+',rel)
            source=args.run if rel=='.' else args.run+'/'+rel
            target=args.remote+'/'+('run-complete' if rel=='.' else rel.replace('/','__'))+'.tar.gz'
            receipt=stream_snapshot(ssh,source,target,args.local)
            receipt.update(relative_path=rel,verified_utc=datetime.now(timezone.utc).isoformat())
            serialized=json.dumps(receipt)+'\n'
            remote_python(f"from pathlib import Path\nPath({(source+'/backup-verified.json')!r}).write_text({serialized!r})\n")
            print('WORKSTATION_BACKUP_VERIFIED',rel,flush=True)
            if rel in ('.','run-metadata'):return
        if not pending:
            done=json.loads(remote_python(f"from pathlib import Path\nimport json\nprint(json.dumps(Path({(args.run+'/loop-finished.json')!r}).exists()))\n"))
            if done:return
        time.sleep(5)
    raise TimeoutError('Mind workstation backup window ended.')


if __name__=='__main__':main()
