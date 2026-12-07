"""Existing source allowlist and notebook syntax checks, without executing notebooks."""
import ast, hashlib, json, pathlib, subprocess, unicodedata
paths = {p for p in subprocess.check_output(['git', 'ls-files', '-z']).decode().split('\0') if p}
expected = set(pathlib.Path('PUBLIC_FILES.txt').read_text().splitlines())
# Private maintenance files never enter the public source tree or release archive.
research = {
    "research/PRISM-U-27B_plan.zip": "3c516403db1c924507dfb6722912f78acceaa5268510d6420f5a8a3e5b8d7239",
    "research/benchmarks/benchmark-reference.json": "16cc9ed4bb5381c610c27d4fde5621d3d9b2d64379dede7d4e5f56bc8699be52",
    "research/benchmarks/leaderboard.csv": "416567ac88b8329803658d64f8a0d54f9f709a82e9b90f8f600d83dc191d6d94",
    "research/benchmarks/targets.json": "35b37d28ba606d960fc2b3f8d2e7f3e891a0efca8a62785d74e14c6d4b6c13e6",
    "research/paper-reading-list.json": "2a48941dca879de1254a559bb057d00ff14143c38f404326aaae6e9134e21046",
    "research/third-party-mind.md": "082732a7be2f1aabf4208819f77d1364c6bfebf543999f54d71550a61b4e4378",
}
assert not expected.intersection(research)
private_paths = {'.gitea/workflows/ci.yml'} | research.keys()
present_private = paths & private_paths
assert not expected.intersection(private_paths)
assert not present_private or present_private == private_paths, 'Incomplete private maintenance checkout'
for name in present_private & research.keys():
    digest = research[name]
    item = pathlib.Path(name)
    assert item.is_file() and not item.is_symlink() and hashlib.sha256(item.read_bytes()).hexdigest() == digest, name
assert paths == expected | present_private, ('source allowlist mismatch', sorted(paths ^ (expected | present_private)))
assert len({unicodedata.normalize('NFC', p).casefold() for p in paths}) == len(paths)
total = 0
for name in expected:
    p = pathlib.Path(name)
    assert '.gitea' not in p.parts or name == '.gitea/workflows/ci.yml', name
    assert p.is_file() and not p.is_symlink(), name
    assert not {'artifacts', 'data', 'models', 'weights', 'checkpoints', 'node_modules', 'source-artifact'}.intersection(p.parts), name
    assert p.suffix not in {'.zip', '.bin', '.pt', '.pth', '.safetensors', '.jsonl', '.db', '.sqlite'}, name
    assert p.stat().st_size <= 10 * 1024 * 1024, name
    p.read_text()
    total += p.stat().st_size
    if p.suffix == '.ipynb':
        nb = json.loads(p.read_text())
        assert nb['nbformat'] == 4
        for cell in nb['cells']:
            assert not cell.get('outputs') and cell.get('execution_count') is None
            if cell['cell_type'] == 'code':
                code = ''.join(cell['source'])
                code = '\n'.join('pass' if line.lstrip().startswith(('!', '%')) else line for line in code.splitlines())
                ast.parse(code, filename=name)
assert total <= 100 * 1024 * 1024
print(json.dumps({'source_files': len(paths), 'python_sources': sum(pathlib.Path(p).suffix == '.py' for p in paths), 'notebooks': sum(pathlib.Path(p).suffix == '.ipynb' for p in paths), 'source_bytes': total}))
