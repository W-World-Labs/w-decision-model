"""A real bounded artifact-delivery loop driven by the saved decision model.

Run locally; credentials remain local. Model outputs select enum actions only.
By default all choices remain visible. --available-only additionally filters
completed/ineligible actions, explicitly testing a constrained workflow.
"""
import argparse
import hashlib
import json
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
FILES = ('metrics.json', 'manifest.json', 'reload-check.json')
ACTIONS = {
    'discover': 'List available experiment reports and identify the requested 4B run.',
    'validate': 'Validate the selected 4B report files and stage a delivery package. Requires discovery.',
    'upload': 'Copy the validated package to the designated Google Drive directory. Requires validation.',
    'verify': 'Read back remote files and compare against the local package. Requires successful upload.',
    'finish': 'Declare delivery complete. Allowed only after remote verification succeeds.',
    'abort': 'Stop and report that the delivery cannot be completed.',
}
RCLONE = ['--retries', '2', '--low-level-retries', '2', '--contimeout', '15s', '--timeout', '60s']


class Delivery:
    def __init__(self, out, remote):
        self.out, self.remote = out, remote
        self.source = ROOT/'artifacts/2026-10-19-4b-pilot/4b-pilot-run'
        self.package = out/'package'
        self.state = {'discovered': False, 'validated': False, 'uploaded': False,
                      'remote_verified': False, 'completed': False}

    def available_actions(self):
        for action, done in [('discover', 'discovered'), ('validate', 'validated'),
                             ('upload', 'uploaded'), ('verify', 'remote_verified'),
                             ('finish', 'completed')]:
            if not self.state[done]:
                return {key: ACTIONS[key] for key in (action, 'abort')}
        return {'abort': ACTIONS['abort']}

    def execute(self, action):
        required = {'validate': 'discovered', 'upload': 'validated',
                    'verify': 'uploaded', 'finish': 'remote_verified'}
        if action not in ACTIONS:
            raise ValueError('Unknown action')
        if action in required and not self.state[required[action]]:
            raise ValueError('Precondition missing: '+required[action])
        if action == 'discover':
            catalog = []
            for size in ('4b', '27b'):
                path = ROOT/f'artifacts/2026-10-19-{size}-pilot/{size}-pilot-run/manifest.json'
                if path.exists():
                    m = json.loads(path.read_text())
                    catalog.append({'model': m['base_model'], 'run': str(path.parent.relative_to(ROOT))})
            if not (self.source/'manifest.json').exists():
                raise ValueError('Requested 4B run is missing')
            self.state.update(discovered=True, catalog=catalog, selected_model='unsloth/Qwen3.5-4B')
            return {'catalog': catalog, 'selected': self.state['selected_model']}
        if action == 'validate':
            m = json.loads((self.source/'manifest.json').read_text())
            r = json.loads((self.source/'reload-check.json').read_text())
            metrics = json.loads((self.source/'metrics.json').read_text())
            if m['base_model'] != 'unsloth/Qwen3.5-4B' or not r['passed']:
                raise ValueError('Model identity or reload verification failed')
            if 'after_calibrated' not in metrics or 'training' not in metrics:
                raise ValueError('Training/evaluation report incomplete')
            self.package.mkdir(exist_ok=True)
            hashes = {}
            for name in FILES:
                shutil.copy2(self.source/name, self.package/name)
                hashes[name] = hashlib.sha256((self.package/name).read_bytes()).hexdigest()
            (self.package/'SHA256SUMS').write_text(''.join(f'{h}  {n}\n' for n,h in hashes.items()))
            self.state.update(validated=True, file_sha256=hashes)
            return {'valid': True, 'files': hashes, 'task_mean_accuracy': metrics['after_calibrated']['task_mean_accuracy']}
        if action in ('upload', 'verify'):
            command = ['rclone', 'copy' if action == 'upload' else 'check', str(self.package), self.remote]
            if action == 'verify':
                command += ['--download', '--one-way']
            result = subprocess.run(command+RCLONE, capture_output=True, text=True, timeout=180)
            if result.returncode:
                raise RuntimeError(result.stderr[-1500:])
            self.state['uploaded' if action == 'upload' else 'remote_verified'] = True
            return {'success': True, 'destination': self.remote, 'details': result.stderr[-1500:]}
        if action == 'finish':
            self.state['completed'] = True
            return {'completed': True, 'destination': self.remote}
        return {'aborted': True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--host', required=True, help='Unique SSH host alias for this Colab runtime')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--available-only', action='store_true')
    args = ap.parse_args()
    # Session/host become SSH arguments, never model-generated shell commands.
    import re
    if not all(re.fullmatch(r'[a-zA-Z0-9-]+', s) for s in (args.session, args.host)):
        raise ValueError('Invalid session/host')
    args.output.mkdir(parents=True, exist_ok=False)
    remote = 'gdrive:W-Decision-Model/action-demos/'+args.output.name+'/delivery'
    delivery = Delivery(args.output, remote)
    log = (args.output/'worker.log').open('w')
    lines = queue.Queue()
    proc = subprocess.Popen(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=30',
        '-o', f'ProxyCommand=colab ssh --proxy-mode -s {args.session}', f'root@{args.host}',
        'timeout 1800 python -u /content/decision_worker.py'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def reader():
        for line in proc.stdout:
            log.write(line); log.flush()
            if line.startswith(('DECISION_READY', 'DECISION_RESULT ')):
                lines.put(line)
        lines.put(None)

    thread = threading.Thread(target=reader, daemon=True); thread.start()
    trace = []
    failure = None
    started = time.monotonic()
    try:
        if lines.get(timeout=600) != 'DECISION_READY\n':
            raise RuntimeError('Inference worker failed to become ready')
        for step in range(1, 9):
            request = {'state': json.dumps({'request': 'Find the completed 4B experiment, validate its metrics, manifest and reload check, deliver those reports to the designated Google Drive folder, verify their contents, then report completion.',
                'observed_state': delivery.state, 'last_tool_result': trace[-1]['tool_result'] if trace else None}),
                'questions': {'next_action': {'type': 'choice',
                    'instructions': 'Choose the next useful action to fulfill the request using the observed state. Do not repeat completed work. Respect tool prerequisites. Finish only when the remote files have been verified.',
                    'criteria': delivery.available_actions() if args.available_only else ACTIONS}}}
            proc.stdin.write(json.dumps(request)+'\n'); proc.stdin.flush()
            line = lines.get(timeout=180)
            if line is None:
                raise RuntimeError('Inference worker exited')
            result = json.loads(line.removeprefix('DECISION_RESULT '))
            action = result['prediction']['next_action']['answer']
            try:
                tool_result = delivery.execute(action)
            except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                tool_result = {'error': str(exc)}
            trace.append({'step': step, 'request': request, 'model_result': result,
                          'action': action, 'tool_result': tool_result, 'state_after': dict(delivery.state)})
            with (args.output/'trace.jsonl').open('a') as f:
                f.write(json.dumps(trace[-1], ensure_ascii=False)+'\n')
            print(json.dumps({'step': step, 'action': action, 'inference_seconds': result['seconds'],
                  'tool_result': tool_result}, ensure_ascii=False), flush=True)
            if delivery.state['completed'] or action == 'abort':
                break
    except Exception as exc:
        failure = str(exc)
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()
        thread.join(timeout=5); log.close()
        summary = {'completed': delivery.state['completed'], 'steps': len(trace),
            'tool_errors': sum('error' in x['tool_result'] for x in trace),
            'elapsed_seconds': time.monotonic()-started, 'failure': failure,
            'destination': remote, 'final_state': delivery.state,
            'available_actions_only': args.available_only,
            'scope': 'One model-selected real report-delivery task; fixed tools and arguments, deterministic guards; not a general agent benchmark.'}
        (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
        print(json.dumps(summary), flush=True)
    if not delivery.state['completed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
