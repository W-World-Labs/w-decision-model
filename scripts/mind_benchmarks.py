"""Small, pinned WebMainBench/olmOCR-bench parsing baselines, separate from KG.

Run on the owned host. Downloads, source content and parser outputs stay there.
Official metric implementations are imported from unmodified pinned checkouts.
No provider calls, runtime package/model downloads or training are implicit.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import time
import types
import urllib.request
import urllib.parse


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(path, value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def jsonl(path, rows):path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))


def read_jsonl(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def fetch(url, path, ledger, max_bytes=128*1024*1024):
    assert url.startswith(('https://huggingface.co/','https://nlp.cs.washington.edu/'))
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        ledger.append(dict(url=url,path=str(path),bytes=path.stat().st_size,sha256=sha(path),cache_hit=True));return path
    start=time.monotonic();attempts=[]
    for attempt in range(3):
        temp=path.with_suffix(path.suffix+'.partial')
        try:
            with urllib.request.urlopen(url,timeout=60) as response,temp.open('wb') as f:
                size=0
                while chunk:=response.read(1024*1024):
                    size+=len(chunk);assert size<=max_bytes,'download_size_limit';f.write(chunk)
            temp.replace(path)
            ledger.append(dict(url=url,path=str(path),bytes=size,sha256=sha(path),attempts=attempt+1,
                retry_failures=attempts,seconds=time.monotonic()-start,cache_hit=False));return path
        except Exception as error:
            temp.unlink(missing_ok=True);attempts.append(type(error).__name__)
            if attempt==2:raise
            time.sleep(2)


def hf_json(endpoint):
    for attempt in range(3):
        try:
            with urllib.request.urlopen('https://huggingface.co/api/datasets/'+endpoint,timeout=45) as r:return json.load(r)
        except Exception:
            if attempt==2:raise
            time.sleep(2)


def prepare(root, upstream):
    from bs4 import BeautifulSoup
    assert not (root/'manifest.json').exists(),'already_frozen'
    root.mkdir(parents=True,exist_ok=True)
    ledger=read_jsonl(root/'acquisition.jsonl') if (root/'acquisition.jsonl').exists() else []
    pins={name:subprocess.check_output(['git','-C',str(upstream/name),'rev-parse','HEAD'],text=True).strip()
        for name in ('webmainbench','olmocr')}
    for name in pins:
        assert not subprocess.check_output(['git','-C',str(upstream/name),'status','--porcelain'],text=True),'upstream_checkout_dirty'
    pin_path=root/'acquisition-pins.json'
    if pin_path.exists():
        fixed=json.loads(pin_path.read_text());assert fixed['upstream']==pins
        web_sha=fixed['web_sha'];olm_sha=fixed['olm_sha']
    else:
        web_sha=hf_json('opendatalab/WebMainBench')['sha'];olm_sha=hf_json('allenai/olmOCR-bench')['sha']
        write(pin_path,dict(upstream=pins,web_sha=web_sha,olm_sha=olm_sha))
    web_path=fetch('https://huggingface.co/datasets/opendatalab/WebMainBench/resolve/'+web_sha+'/WebMainBench_545.jsonl',root/'raw/WebMainBench_545.jsonl',ledger)
    jsonl(root/'acquisition.jsonl',ledger)
    web_rows=read_jsonl(web_path);chosen=[];domains=set()
    for row in sorted(web_rows,key=lambda r:hashlib.sha256(str(r.get('track_id',r.get('id'))).encode()).hexdigest()):
        domain=urllib.parse.urlparse(row.get('url','')).netloc
        if domain in domains:continue
        reference=row.get('groundtruth_content');assert isinstance(reference,str)
        if not reference.strip():continue
        soup=BeautifulSoup(row['html'],'lxml')
        for tag in soup.find_all(True):
            for attribute in list(tag.attrs):
                if attribute.startswith('cc-'):del tag.attrs[attribute]
        source=str(soup);assert 'cc-select' not in source
        case='web-'+str(row.get('track_id',row.get('id')))
        chosen.append(dict(id=case,group_id=domain,input_html=source,url=row.get('url'),reference=reference,
            split='dev' if len(chosen)<2 else 'test',input_sha256=hashlib.sha256(source.encode()).hexdigest()))
        domains.add(domain)
        if len(chosen)==8:break
    assert len(chosen)==8;jsonl(root/'web.jsonl',chosen)
    pdfs=[];rule_rows=[]
    categories=('headers_footers','multi_column','old_scans','tables')
    for category in categories:
        rule_file='table_tests' if category=='tables' else category
        rules=fetch('https://huggingface.co/datasets/allenai/olmOCR-bench/resolve/'+olm_sha+'/bench_data/'+rule_file+'.jsonl',root/('raw/'+category+'.jsonl'),ledger,max_bytes=8*1024*1024)
        jsonl(root/'acquisition.jsonl',ledger)
        rules=read_jsonl(rules);by_pdf=defaultdict(list)
        for rule in rules:by_pdf[rule['pdf']].append(rule)
        name=min(by_pdf,key=lambda s:hashlib.sha256(s.encode()).hexdigest())
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        path=fetch('https://huggingface.co/datasets/allenai/olmOCR-bench/resolve/'+olm_sha+'/bench_data/pdfs/'+name,root/'pdfs'/name,ledger,max_bytes=32*1024*1024)
        jsonl(root/'acquisition.jsonl',ledger)
        pdfs.append(dict(id=name,path=str(path),category=category,sha256=sha(path),split='test'))
        rule_rows.extend(dict(rule=r,category=category) for r in by_pdf[name])
    jsonl(root/'pdfs.jsonl',pdfs);jsonl(root/'pdf-rules.jsonl',rule_rows)
    # Scoring references are deliberately separate from inference inputs.
    jsonl(root/'web-inputs.jsonl',[{k:r[k] for k in ('id','group_id','input_html','url','split','input_sha256')} for r in chosen])
    # Verify cached and freshly fetched bytes against the pinned repository's
    # Git blob/LFS identity, including files adopted after an interrupted run.
    trees={}
    for record in ledger:
        repo,tail=record['url'].split('/datasets/')[1].split('/resolve/')
        revision,name=tail.split('/',1);parent=str(Path(name).parent)
        key=(repo,revision,parent)
        if key not in trees:trees[key]=hf_json(repo+'/tree/'+revision+('/'+parent if parent!='.' else ''))
        meta=next(x for x in trees[key] if x['path']==name);path=Path(record['path'])
        assert path.stat().st_size==meta['size']
        if meta.get('lfs'):assert sha(path)==meta['lfs']['oid']
        else:
            digest=hashlib.sha1(('blob '+str(path.stat().st_size)+'\0').encode());digest.update(path.read_bytes())
            assert digest.hexdigest()==meta['oid']
        record['pinned_upstream_content_verified']=True
    write(root/'acquisition.json',ledger)
    write(root/'manifest.json',dict(protocol_id='mind-parsing-baselines-v1',upstream=pins,
        hf_revisions=dict(webmainbench=web_sha,olmocr_bench=olm_sha),counts=dict(web=8,pdf=4,pdf_rules=len(rule_rows)),
        files={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in root.rglob('*') if p.is_file()},
        scope='Small frozen parsing subsets, not full leaderboard or graph extraction scores. Domains grouped; PDFs evaluation-only.',
        label_leakage_prevention='All cc-* HTML attributes stripped before tools/models; gold text and PDF rules never enter inference input.',
        limitations=['Only four selected PDF categories; no claim of comprehensive math OCR coverage.','Acquisition uses declared public benchmark artifacts, not live-news crawler reliability.','No dataset redistribution rights inferred from code licenses.']))


def web_metric(upstream):
    # Import the two required official metric modules without importing optional
    # remote extractors or heavyweight inference backends from package __init__.
    for name,folder in [('webmainbench',upstream/'webmainbench/webmainbench'),
                        ('webmainbench.metrics',upstream/'webmainbench/webmainbench/metrics')]:
        package=types.ModuleType(name);package.__path__=[str(folder)];sys.modules[name]=package
    return importlib.import_module('webmainbench.metrics.text_metrics').TextRougeNgramMetric('rouge_n')


def verify(root, upstream):
    m=json.loads((root/'manifest.json').read_text())
    for name,pin in m['upstream'].items():
        assert subprocess.check_output(['git','-C',str(upstream/name),'rev-parse','HEAD'],text=True).strip()==pin
        assert not subprocess.check_output(['git','-C',str(upstream/name),'status','--porcelain'],text=True)
    for name,meta in m['files'].items():assert sha(root/name)==meta['sha256']


def run_tools(root,upstream,output):
    from markdownify import markdownify
    import trafilatura
    from pypdf import PdfReader
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LTTextContainer
    verify(root,upstream);output.mkdir(parents=True,exist_ok=False)
    metric=web_metric(upstream);summary={};details=[]
    for name in ('markdownify','trafilatura'):
        scores=[];elapsed=0;errors=0;folder=output/name;folder.mkdir()
        for row in read_jsonl(root/'web.jsonl'):
            start=time.perf_counter()
            try:
                value=markdownify(row['input_html'],strip=['a','img']) if name=='markdownify' else trafilatura.extract(row['input_html'],output_format='markdown',include_tables=True,include_comments=False) or ''
                error=None
            except Exception as e:value='';error=type(e).__name__;errors+=1
            elapsed+=time.perf_counter()-start;(folder/(hashlib.sha256(row['id'].encode()).hexdigest()+'.md')).write_text(value)
            result=metric.calculate(value,row['reference']);assert result.success,result.error_message
            scores.append(result.score);details.append(dict(id=row['id'],tool=name,split=row['split'],score=result.score,error=error))
        summary[name]=dict(records=len(scores),rouge5_f1=sum(scores)/len(scores),seconds=elapsed,errors=errors,
            scope='Pinned official TextRougeNgramMetric (jieba/5-gram), human markdown reference, eight-document subset')
    sys.path.insert(0,str(upstream/'olmocr'))
    from olmocr.bench.tests import load_single_test
    rules=read_jsonl(root/'pdf-rules.jsonl');pdfs=read_jsonl(root/'pdfs.jsonl')
    # Match benchmark.py's default: add a baseline check for each PDF that
    # does not already have one, and macro-average its own JSONL category.
    baseline_added=0
    for row in pdfs:
        if not any(x['rule']['pdf']==row['id'] and x['rule']['type']=='baseline' for x in rules):
            rules.append(dict(category='baseline',rule=dict(id=row['id']+'_baseline',pdf=row['id'],page=1,type='baseline')))
            baseline_added+=1
    for name in ('pypdf','pdfminer.six'):
        outputs={};seconds=0;errors=0;folder=output/name;folder.mkdir()
        for row in pdfs:
            start=time.perf_counter()
            try:
                if name=='pypdf':pages=[p.extract_text() or '' for p in PdfReader(row['path']).pages]
                else:
                    pages=[''.join(item.get_text() for item in page if isinstance(item,LTTextContainer)) for page in extract_pages(row['path'])]
                error=None
            except Exception as e:pages=[''];error=type(e).__name__;errors+=1
            seconds+=time.perf_counter()-start
            for i,text in enumerate(pages,1):outputs[(row['id'],i)]=text
            jsonl(folder/(hashlib.sha256(row['id'].encode()).hexdigest()+'.jsonl'),[dict(page=i,text=t) for i,t in enumerate(pages,1)])
        categories=defaultdict(list);types_count=Counter();unsupported=Counter();passed=0
        for item in rules:
            rule=item['rule'];types_count[rule['type']]+=1;error=None;reason=None
            if rule['type']=='math':
                unsupported['math_requires_rendering_backend']+=1;ok=False;error='unsupported_math_rendering'
            else:
                try:ok,reason=load_single_test(rule).run(outputs.get((rule['pdf'],rule['page']),''))
                except Exception as e:ok=False;error=type(e).__name__
            passed+=bool(ok);categories[item['category']].append(int(ok))
            details.append(dict(tool=name,id=rule['id'],category=item['category'],type=rule['type'],passed=bool(ok),error=error,failure_reason=reason if not ok else None))
        summary[name]=dict(pdf_records=len(pdfs),checks=len(rules),passed=passed,check_pass_rate=passed/max(1,len(rules)),
            category_macro=sum(sum(v)/len(v) for v in categories.values())/len(categories),
            by_category={k:dict(checks=len(v),pass_rate=sum(v)/len(v)) for k,v in categories.items()},
            unsupported=dict(unsupported),by_type=dict(types_count),seconds=seconds,parse_errors=errors,
            generated_baseline_checks=baseline_added,empty_output_pages=sum(not text.strip() for text in outputs.values()),
            scope='Official check implementations on four frozen pages. Unsupported math checks counted as failures; no synthetic successes. Not full olmOCR-bench score.')
    jsonl(output/'details.jsonl',details);write(output/'summary.json',summary)
    (output/'environment.txt').write_bytes(subprocess.check_output(['uv','pip','freeze','--python',sys.executable]))
    print(json.dumps(summary))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','tools'));p.add_argument('--data',type=Path,required=True)
    p.add_argument('--upstream',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.command=='prepare':prepare(a.data,a.upstream)
    else:assert a.output;run_tools(a.data,a.upstream,a.output)
