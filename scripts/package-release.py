#!/usr/bin/env python3
"""Package only the exact reviewed Git source, never local experiment files."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile


def git(*args):
    return subprocess.check_output(["git", *args], text=True, timeout=30).strip()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    sha = git("rev-parse", "HEAD")
    repository = "W-World-Labs/w-decision-model"
    if (not re.fullmatch(r"[0-9a-f]{40}", sha) or os.environ["SOURCE_SHA"] != sha
            or os.environ["SOURCE_REPOSITORY"] != repository):
        raise SystemExit("Checkout differs from event source")
    subprocess.run(["git", "diff", "--exit-code", "HEAD"], check=True, timeout=30)
    version = Path("VERSION").read_text().strip()
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise SystemExit("Invalid source version")
    ref = os.environ["SOURCE_REF"]
    if ref.startswith("refs/tags/"):
        if os.environ.get("SOURCE_EVENT") != "push" or ref != "refs/tags/v" + version:
            raise SystemExit("Release requires a matching version tag push")
        if git("rev-parse", ref + "^{commit}") != sha or git("rev-parse", "origin/main") != sha:
            raise SystemExit("Release tag and main must match the event commit")

    public_files = set(Path("PUBLIC_FILES.txt").read_text().splitlines())
    sources = {}
    entries = subprocess.check_output(["git", "ls-tree", "-rz", "HEAD"], timeout=30)
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        metadata, name = entry.split(b"\t", 1)
        mode, kind, object_id = metadata.decode().split()
        name = name.decode()
        if name not in public_files:
            continue
        if kind != "blob" or mode not in {"100644", "100755"}:
            raise SystemExit("Unsupported source entry: " + name)
        payload = subprocess.check_output(["git", "cat-file", "blob", object_id], timeout=30)
        if payload != Path(name).read_bytes():
            raise SystemExit("Working source differs from Git: " + name)
        sources[name] = {"size": len(payload), "sha256": digest(payload), "mode": mode}
    if sources.keys() != public_files:
        raise SystemExit("Source differs from reviewed allowlist")

    dist = Path("dist")
    dist.mkdir(exist_ok=False)
    prefix = "w-decision-model-" + version
    archive = dist / (prefix + "-source.tar.gz")
    source_tar = subprocess.check_output(["git", "-c", "tar.umask=0022", "archive", "--format=tar", sha, "--", *sorted(public_files)], timeout=30)
    archive.write_bytes(gzip.compress(source_tar, mtime=0))
    with tarfile.open(archive) as bundle:
        members = [m for m in bundle.getmembers() if not m.isdir()]
        if len(members) != len(sources) or {m.name for m in members} != sources.keys():
            raise SystemExit("Archive file set differs from reviewed Git source")
        for member in members:
            expected = sources[member.name]
            if (not member.isfile() or member.size != expected["size"]
                    or digest(bundle.extractfile(member).read()) != expected["sha256"]
                    or member.mode != (0o755 if expected["mode"] == "100755" else 0o644)):
                raise SystemExit("Archive bytes or mode differ: " + member.name)

    identity = dist / "SOURCE.json"
    identity.write_text(json.dumps({"repository": repository, "commit": sha,
        "tree": git("rev-parse", "HEAD^{tree}"), "version": version}, indent=2) + "\n")
    sums = dist / "SHA256SUMS"
    sums.write_text("".join(f"{digest(p.read_bytes())}  {p.name}\n" for p in (archive, identity)))
    manifest = {
        "repository": repository, "git_sha": sha, "version": version,
        "distribution": "reviewed MIT application source with Apache-2.0 Clef and separate dependency notices",
        "verification": "source boundary, Python and notebook syntax, original CPU synthetic checks, exact Git archive bytes/modes",
        "source_archive": archive.name, "source_files": sources,
        "excluded": "No experiment records, corpora, model weights, provider outputs, runtime configuration or private history are included",
        "unverified": ["product runtime", "GPU behavior", "model quality", "real-data acceptance", "production deployment"],
        "assets": [{"name": p.name, "size": p.stat().st_size, "sha256": digest(p.read_bytes())}
                   for p in (archive, identity, sums)],
    }
    (dist / "release-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"git_sha": sha, "version": version, "source_files": len(sources),
                      "assets": manifest["assets"]}))


if __name__ == "__main__":
    main()
