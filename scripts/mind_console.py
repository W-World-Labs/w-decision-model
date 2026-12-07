"""Loopback Flask control plane; background work is owned by the durable job queue."""
import argparse
import getpass
import json
import logging
import os
from pathlib import Path
import secrets

from flask import Flask, abort, jsonify, redirect, render_template, request
from mind_api import Manager, PROVIDER


def create_app(manager):
    root=Path(__file__).resolve().parents[1]/'console'
    app=Flask(__name__,template_folder=str(root),static_folder=str(root/'static'))
    app.config.update(MAX_CONTENT_LENGTH=131072,TRUSTED_HOSTS=['127.0.0.1','localhost'])
    csrf=secrets.token_urlsafe(32)

    @app.before_request
    def protect():
        if request.method=='POST':
            origin=request.headers.get('Origin')
            if origin and origin!=request.host_url.rstrip('/'):abort(403)
            supplied=request.headers.get('X-Control-Token') or request.form.get('csrf_token','')
            if not secrets.compare_digest(supplied,csrf):abort(403)

    @app.after_request
    def headers(response):
        response.headers.update({'Cache-Control':'no-store','X-Content-Type-Options':'nosniff',
            'Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            'Referrer-Policy':'no-referrer'})
        return response

    def body():
        if request.is_json:return request.get_json()
        result=request.form.to_dict();result.pop('csrf_token',None)
        result['auto_concurrency']='auto_concurrency' in request.form
        if 'task' in result:result['task']=json.loads(result['task'])
        if 'targets' in result:result['targets']=dict(zip(('train','dev','calibration','test'),map(int,result['targets'].split(','))))
        return result

    def result(value):
        return jsonify(value) if request.is_json else redirect('/')

    @app.get('/')
    def home():return render_template('index.html',state=manager.public_state(),csrf=csrf)

    @app.get('/api/state')
    def state():return jsonify(manager.public_state())

    @app.post('/api/credential')
    def credential():
        if any(j['status'] in ('running','queued','pausing','cancelling') for j in manager.jobs.values()):raise ValueError('先暂停任务并等待收尾，再更换凭据。')
        key=PROVIDER.validate_key(str(body().get('key','')).strip())
        manager.key=key;return result(dict(ready=True))

    @app.post('/api/credential/clear')
    def clear_credential():
        if any(j['status'] in ('running','queued','pausing','cancelling') for j in manager.jobs.values()):raise ValueError('先暂停任务并等待当前请求收尾，再清除凭据。')
        manager.key=None;return result(dict(ready=False))

    @app.post('/api/jobs')
    def create():return result(dict(id=manager.create(body())))

    @app.post('/api/training-loop/<action>')
    def control_loop(action):return result(manager.control_loop(action))

    @app.post('/api/jobs/<id>/<action>')
    def control(id,action):
        if id not in manager.jobs:abort(404)
        values=body()
        if action=='mode':return result(manager.set_mode(id,values.get('response_mode')))
        return result(dict(status=manager.control(id,action,bool(values.get('retry_uncertain')),values.get('budget_usd'))))

    @app.post('/api/jobs/<id>/quality')
    def quality(id):
        if id not in manager.jobs:abort(404)
        return result(manager.quality(id))

    @app.post('/api/cache/<action>')
    def cache(action):
        if action not in ('stats','prune','clear'):abort(404)
        namespace=body().get('namespace')
        return result(manager.cache_control(action,namespace))

    @app.errorhandler(AssertionError)
    @app.errorhandler(ValueError)
    @app.errorhandler(RuntimeError)
    def invalid(error):
        # No request bodies, source text or upstream response bodies in logs.
        message=str(error)[:200] or '参数不符合任务规范。'
        if manager.key and manager.key in message:message='操作失败，请检查配置。'
        return jsonify(error=message),400

    return app


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state',type=Path,required=True,help='Workstation metadata only, outside git.')
    p.add_argument('--ssh-config',type=Path,required=True);p.add_argument('--host',default='authorized-gpu')
    p.add_argument('--remote-python',default='/private/decision-runs/runtime/.venv/bin/python')
    p.add_argument('--drive',help='Removed: owned/local tasks use local snapshots only.')
    p.add_argument('--port',type=int,default=18765)
    p.add_argument('--observed-run',type=Path,help='Optional existing training run aggregate metadata, read only.')
    p.add_argument('--read-key',action='store_true',help='Read a credential without echo; retained in this process only.')
    args=p.parse_args()
    if args.drive is not None:p.error('--drive is no longer supported; owned/local tasks use local snapshots only.')
    assert 1024<=args.port<=65535
    assert args.remote_python.startswith('/private/decision-runs/') and re_host(args.host)
    manager=Manager(args.state,args.ssh_config,args.host,args.remote_python,args.observed_run)
    env_key='ANTHROPIC_AUTH_TOKEN' if PROVIDER.protocol=='anthropic' else 'OPENAI_API_KEY'
    key=os.environ.pop('MIND_API_KEY',None)
    alias_key=os.environ.pop(env_key,None)
    key=key or alias_key
    if args.read_key:key=getpass.getpass('API credential (memory only): ').strip()
    if key:manager.key=PROVIDER.validate_key(key)
    logging.getLogger('werkzeug').setLevel(logging.ERROR)
    create_app(manager).run(host='127.0.0.1',port=args.port,threaded=True,debug=False,use_reloader=False)


def re_host(value):
    import re
    return bool(re.fullmatch('[A-Za-z0-9_.-]+',value))


if __name__=='__main__':main()
