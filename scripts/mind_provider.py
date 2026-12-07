"""Standard OpenAI/Anthropic transports; credentials remain with the caller."""
import ipaddress
import json
import math
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

DEFAULT_MODEL='Qwen4-35B-A3B-NVFP4'


class Backpressure(RuntimeError):
    def __init__(self,status,retry_after):
        super().__init__('gateway_backpressure_'+str(status));self.status=status;self.retry_after=retry_after


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        raise HTTPError(req.full_url,code,'Provider redirects are not followed.',headers,fp)


class Provider:
    def __init__(self,endpoint,model,protocol='openai',rates=None):
        self.endpoint=endpoint.rstrip('/');self.model=model;self.protocol=protocol;self.rates=rates
        url=urlsplit(self.endpoint)
        try:self.direct_lan=ipaddress.ip_address(url.hostname) in ipaddress.ip_network('10.0.0.0/16')
        except ValueError:self.direct_lan=False
        if not (url.hostname and url.username is None and url.password is None and not (url.query or url.fragment)
                and (url.scheme=='https' or (url.scheme=='http' and self.direct_lan))):
            raise ValueError('Use HTTPS, or an explicit 10.0.0.0/16 direct HTTP endpoint; no URL credentials/query/fragment.')
        if protocol not in ('openai','anthropic') or not model:raise ValueError('Configure an API protocol and model.')
        if rates is not None:
            if set(rates)!={'input','output','cached'} or not all(math.isfinite(v) and v>=0 for v in rates.values()):
                raise ValueError('Configure finite non-negative input/output/cached prices.')
        self.opener=build_opener(*([ProxyHandler({})] if self.direct_lan else []),NoRedirect())

    @classmethod
    def from_env(cls):
        protocol=os.environ.get('MIND_API_PROTOCOL','openai')
        alias='ANTHROPIC_BASE_URL' if protocol=='anthropic' else 'OPENAI_BASE_URL'
        endpoint=os.environ.get('MIND_API_ENDPOINT',os.environ.get(alias,'https://gateway.example.invalid/v1'))
        names={key:'MIND_API_'+key.upper()+'_USD_PER_MILLION' for key in ('input','output','cached')}
        rates=None
        if any(name in os.environ for name in names.values()):
            if not all(name in os.environ for name in names.values()):raise ValueError('Set all three API prices explicitly.')
            rates={key:float(os.environ[name])/1_000_000 for key,name in names.items()}
        return cls(endpoint,os.environ.get('MIND_API_MODEL',DEFAULT_MODEL),protocol,rates)

    def validate_key(self,key):
        if not isinstance(key,str) or not (1<=len(key)<512) or any(c.isspace() or ord(c)<32 for c in key):
            raise ValueError('请输入非空 API 凭据，不得含空白或控制字符。')
        if not self.direct_lan and len(key)<20:raise ValueError('短占位凭据仅适用于 10.0.0.0/16 直连入口。')
        return key

    def check_no_key(self,key,value):
        # Short LAN placeholders (e.g. "local") are ordinary words, not secrets.
        if key and not (self.direct_lan and len(key)<20):
            assert key not in json.dumps(value,ensure_ascii=False),'gateway_credential_echo'

    @staticmethod
    def anthropic_result(value):
        usage=value.get('usage') or {};blocks=value.get('content') or []
        prompt=sum(usage.get(k,0) for k in ('input_tokens','cache_read_input_tokens','cache_creation_input_tokens'))
        reason=value.get('stop_reason')
        return dict(id=value.get('id'),model=value.get('model'),
            choices=[dict(message=dict(content=''.join(b.get('text','') for b in blocks if b.get('type')=='text'),
                                       reasoning_content=''.join(b.get('thinking','') for b in blocks if b.get('type')=='thinking')),
                          finish_reason={'end_turn':'stop','stop_sequence':'stop','max_tokens':'length','tool_use':'tool_calls'}.get(reason,reason))],
            usage=dict(prompt_tokens=prompt,completion_tokens=usage.get('output_tokens',0),
                       prompt_tokens_details=dict(cached_tokens=usage.get('cache_read_input_tokens',0))),provider_usage=usage)

    def request(self,path,body,key):
        self.validate_key(key);headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'}
        endpoint=self.endpoint;payload=body
        if self.protocol=='anthropic':
            endpoint=endpoint if endpoint.endswith('/v1') else endpoint+'/v1'
            headers.update({'x-api-key':key,'anthropic-version':'2023-06-01'})
            if path=='/chat/completions':
                path='/messages'
                system='\n\n'.join(m['content'] for m in body['messages'] if m['role']=='system')
                if body.get('response_format',{}).get('type')=='json_object':
                    system+='\nReturn exactly one JSON object, with no Markdown fences, preamble, or trailing commentary.'
                payload=dict(model=body['model'],system=system,messages=[m for m in body['messages'] if m['role']!='system'],
                    max_tokens=body['max_completion_tokens'],temperature=body.get('temperature',0),stream=body.get('stream',False),thinking=dict(type='disabled'))
        req=Request(endpoint+path,data=None if payload is None else json.dumps(payload,ensure_ascii=False,allow_nan=False).encode(),headers=headers)
        started=time.monotonic()
        try:
            with self.opener.open(req,timeout=150) as response:
                if payload and payload.get('stream'):result=self.read_stream(response,started)
                else:
                    result=json.load(response)
                    if self.protocol=='anthropic' and path=='/messages':result=self.anthropic_result(result)
        except HTTPError as exc:
            if exc.code in (429,529):
                try:delay=max(1,float(exc.headers.get('Retry-After','1')))
                except ValueError:delay=1
                raise Backpressure(exc.code,delay) from None
            raise RuntimeError('gateway_http_'+str(exc.code)) from None
        except (URLError,TimeoutError):raise RuntimeError('gateway_result_uncertain') from None
        self.check_no_key(key,result);return result

    def read_stream(self,response,started):
        result=dict(choices=[dict(message=dict(content='',reasoning_content=''),finish_reason=None)])
        content=[];reasoning=[];data=[];first=None;last=None;done=False;anthropic={}
        for raw in response:
            if time.monotonic()-started>150:raise RuntimeError('gateway_stream_result_uncertain')
            line=raw.decode('utf-8').rstrip('\r\n')
            if line.startswith('data:'):data.append(line[5:].lstrip(' '))
            elif line=='' and data:
                payload='\n'.join(data);data=[]
                if payload=='[DONE]':done=True;break
                chunk=json.loads(payload);text=''
                if chunk.get('error') or chunk.get('type')=='error':raise RuntimeError('gateway_stream_result_uncertain')
                if self.protocol=='anthropic':
                    kind=chunk.get('type');delta=chunk.get('delta') or {}
                    if kind=='message_start':anthropic=chunk['message']
                    elif kind=='content_block_start':
                        block=chunk.get('content_block') or {}
                        text=block.get('text','');reasoning.append(block.get('thinking',''))
                    elif kind=='content_block_delta':
                        text=delta.get('text','');reasoning.append(delta.get('thinking',''))
                    elif kind=='message_delta':
                        anthropic.update(delta);anthropic.setdefault('usage',{}).update(chunk.get('usage') or {})
                    elif kind=='message_stop':done=True;break
                else:
                    for field in ('id','model','usage'):
                        if chunk.get(field) is not None:result[field]=chunk[field]
                    for choice in chunk.get('choices',[]):
                        if choice.get('index',0)!=0:continue
                        delta=choice.get('delta') or {};text+=delta.get('content') or ''
                        reasoning.append(delta.get('reasoning_content') or '')
                        if choice.get('finish_reason'):result['choices'][0]['finish_reason']=choice['finish_reason']
                if text:
                    now=time.monotonic();first=now if first is None else first;last=now;content.append(text)
        if self.protocol=='anthropic':result=self.anthropic_result(anthropic)
        if not done or not result['choices'][0]['finish_reason']:raise RuntimeError('gateway_stream_result_uncertain')
        result['choices'][0]['message']=dict(content=''.join(content),reasoning_content=''.join(reasoning))
        result['_timing']=dict(ttft_seconds=first-started if first is not None else None,
            content_span_seconds=last-first if first is not None and last>first else None)
        return result
