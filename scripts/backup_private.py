"""SSH-to-rclone private snapshots. Only receipts, never business data, on Mac."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time


def ssh_args(config,host):
    args=['ssh','-C','-F',str(config),'-o','BatchMode=yes','-o','IPQoS=none']
    return args+[host]


def ssh_proxy(host,port):
    """Per-connection MSS for the workstation-to-private-host path; no OS route/firewall change."""
    import ipaddress
    import os
    import socket
    import threading
    assert ipaddress.ip_address(host).is_private and int(port)==22
    sock=socket.create_connection((host,int(port)),timeout=15)
    # macOS rejects this option before connect; applying it afterwards works.
    sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_MAXSEG,1024);sock.settimeout(None)
    def outgoing():
        try:
            while True:
                data=os.read(0,8192)
                if not data:break
                sock.sendall(data)
            sock.shutdown(socket.SHUT_WR)
        except OSError:pass
    threading.Thread(target=outgoing,daemon=True).start()
    try:
        while True:
            data=sock.recv(8192)
            if not data:break
            sys.stdout.buffer.write(data);sys.stdout.buffer.flush()
    finally:sock.close()


def deploy_source(ssh, destination, files):
    """Small command uploads avoid this owned host's large SSH packet stalls."""
    assert destination.startswith('/private/decision-runs/') and '..' not in Path(destination).parts
    assert all(Path(name).name==name and (name.endswith(('.py','.md')) or name in ('workflow-policy.json','paper-framework.json')) for name in files)
    payload=json.dumps(files,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    encoded=base64.b64encode(gzip.compress(payload,mtime=0)).decode();target=destination+'/.source-base64'
    def execute(code):
        for attempt in range(3):
            try:
                result=subprocess.run(ssh+['python3 -c '+shlex.quote(code)],stdin=subprocess.DEVNULL,capture_output=True,timeout=20)
                if result.returncode==0:return
            except subprocess.TimeoutExpired:pass
            if attempt<2:time.sleep(1)
        raise RuntimeError('ssh_source_deployment_failed')
    for offset in range(0,len(encoded),700):
        prefix=hashlib.sha256(encoded[:offset].encode()).hexdigest()
        code=f"from pathlib import Path;import hashlib;p=Path({target!r});p.parent.mkdir(parents=True,exist_ok=True);s=p.read_text() if p.exists() else '';assert hashlib.sha256(s[:{offset}].encode()).hexdigest()=={prefix!r};p.write_text(s[:{offset}]+{encoded[offset:offset+700]!r})"
        execute(code)
    execute(f'''from pathlib import Path
import json,gzip,base64,hashlib
r=Path({destination!r});data=gzip.decompress(base64.b64decode((r/'.source-base64').read_bytes()))
assert hashlib.sha256(data).hexdigest()=={hashlib.sha256(payload).hexdigest()!r}
for name,text in json.loads(data).items():
 p=r/name
 if p.exists():assert p.read_text()==text
 else:p.write_text(text)
''')


def remote_python(ssh, code, timeout=60):
    result = subprocess.run(ssh+['python3 -c '+shlex.quote(code)], capture_output=True, text=True,
                            check=True, timeout=timeout)
    return json.loads(result.stdout)


def stream_snapshot(ssh, source, remote, receipts, should_stop=None, on_progress=None):
    if should_stop and should_stop():raise RuntimeError('snapshot_cancelled')
    assert source.startswith(('/private/decision-runs/', '/private/decision-data/'))
    assert '..' not in Path(source).parts
    tag = hashlib.sha256((source+'\n'+remote).encode()).hexdigest()[:24]
    code = f'''from pathlib import Path
import hashlib,json,os,tarfile
os.umask(0o077)
source=Path({source!r});assert source.is_dir() and not source.is_symlink()
root=Path('/private/decision-data/mind-backup-snapshots');root.mkdir(parents=True,exist_ok=True)
archive=root/({tag!r}+'.tar.gz')
files=sorted(p for p in source.rglob('*') if p.is_file())
assert all(not p.is_symlink() for p in source.rglob('*')),'snapshot_symlink'
inventory=[dict(path=str(p.relative_to(source)),bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) for p in files]
receipt=archive.with_suffix('.inventory.json')
if archive.exists():
 assert json.loads(receipt.read_text())==inventory,'immutable_snapshot_source_changed'
else:
 tmp=archive.with_suffix('.partial')
 with tarfile.open(tmp,'w:gz',compresslevel=3) as tar:
  for p in files:tar.add(p,arcname=source.name+'/'+str(p.relative_to(source)),recursive=False)
 tmp.chmod(0o400);tmp.rename(archive);receipt.write_text(json.dumps(inventory));receipt.chmod(0o400)
print(json.dumps(dict(path=str(archive),bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),md5=hashlib.file_digest(archive.open('rb'),'md5').hexdigest(),files=len(files))))
'''
    meta = remote_python(ssh, code, timeout=300)
    if on_progress:on_progress(dict(stage='uploading',bytes=meta['bytes'],sha256=meta['sha256']))
    deadline=time.monotonic()+3600
    for attempt in range(3):
        src = subprocess.Popen(ssh+['cat '+shlex.quote(meta['path'])], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        dst = subprocess.Popen(['rclone','rcat',remote,'--size',str(meta['bytes']),'--contimeout','15s',
                                '--timeout','90s','--retries','2'],stdin=src.stdout,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        src.stdout.close();failure=None
        try:
            while True:
                if should_stop and should_stop():raise RuntimeError('snapshot_cancelled')
                if time.monotonic()>=deadline:raise subprocess.TimeoutExpired('rclone',3600)
                try:
                    _,err=dst.communicate(timeout=min(1,max(0.01,deadline-time.monotonic())));break
                except subprocess.TimeoutExpired:continue
            src.wait(timeout=30)
            if src.returncode or dst.returncode:
                raise RuntimeError('snapshot_stream_upload_failed: '+err.decode()[-200:])
        except (subprocess.TimeoutExpired,RuntimeError) as exc:
            failure=exc
        finally:
            if src.poll() is None:src.kill();src.wait()
            if dst.poll() is None:dst.kill();dst.wait()
        if failure is None:break
        if should_stop and should_stop():raise failure
        if attempt==2 or time.monotonic()>=deadline:raise failure
        time.sleep(2)
    for attempt in range(3):
        result = subprocess.run(['rclone','lsjson',remote,'--stat','--hash','--contimeout','15s','--timeout','60s'],
                                capture_output=True,text=True,timeout=90)
        if result.returncode==0:break
        if attempt==2:result.check_returncode()
        time.sleep(2)
    actual = json.loads(result.stdout)
    assert actual['Size']==meta['bytes'] and actual['Hashes']['md5'].lower()==meta['md5'], 'Drive_snapshot_integrity_mismatch'
    if actual['Hashes'].get('sha256'):
        assert actual['Hashes']['sha256'].lower()==meta['sha256'], 'Drive_snapshot_SHA256_mismatch'
    receipt = dict(source=source, remote=remote, archive=meta,
                   provider_hashes=actual['Hashes'],
                   verification='Provider MD5 and byte count match; provider SHA256 also checked when available',
                   credential_policy='Drive credentials on workstation only; no business data on workstation disk')
    receipts.mkdir(parents=True,exist_ok=True)
    (receipts/(tag+'.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    if on_progress:on_progress(dict(stage='verified',bytes=meta['bytes'],sha256=meta['sha256']))
    return receipt


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--ssh-proxy':
        ssh_proxy(sys.argv[2],sys.argv[3]);sys.exit(0)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ssh-config',type=Path,required=True);p.add_argument('--host',default='authorized-gpu')
    p.add_argument('--source',required=True);p.add_argument('--remote',required=True);p.add_argument('--receipts',type=Path,required=True)
    args=p.parse_args()
    result=stream_snapshot(ssh_args(args.ssh_config,args.host),args.source,args.remote,args.receipts)
    print(json.dumps(result))
