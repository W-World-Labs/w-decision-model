"""Freeze 100 arXiv research samples and deterministic governance cases; no GPU."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError,URLError
from urllib.parse import urlencode
from urllib.request import Request,urlopen
import xml.etree.ElementTree as ET


def digest(data):return hashlib.sha256(data).hexdigest()
def dumps(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.partial');temp.write_text(dumps(value)+'\n');temp.replace(path)
def normalize(text):return ' '.join(text.split())


def reference(case):
    source=case['source'];observed=case['observed'];issues=[]
    if source['license_url'] is None:issues.append('MISSING_LICENSE')
    if observed['sha256']!=observed['manifest_sha256']:issues.append('CHECKSUM_MISMATCH')
    if observed['extracted_chars']==0:issues.append('EMPTY_EXTRACTION')
    if observed['title'] is None:issues.append('MISSING_TITLE')
    elif observed['title']!=source['title']:issues.append('METADATA_CONFLICT')
    return dict(record={k:source[k] for k in ('arxiv_id','title','authors','doi','license_url')},issues=sorted(issues),
        disposition='quarantine' if 'CHECKSUM_MISMATCH' in issues else 'review' if issues else 'accept')


_last_fetch=0
def fetch(url,path,maximum=64*1024**2):
    global _last_fetch
    if path.exists():return path.read_bytes()
    for attempt in range(3):
        if time.monotonic()-_last_fetch<3.1:time.sleep(3.1-(time.monotonic()-_last_fetch))
        _last_fetch=time.monotonic()
        try:
            with urlopen(Request(url,headers={'User-Agent':'Mind-Governance-Research/1.0 (bounded private research sample)'}),timeout=45) as response:
                data=response.read(maximum+1);assert len(data)<=maximum,'source_size_limit'
            path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.partial');temp.write_bytes(data);temp.replace(path);return data
        except (HTTPError,URLError,TimeoutError) as e:
            if attempt==2:raise
            delay=3.1
            if isinstance(e,HTTPError) and e.headers.get('Retry-After'):
                try:delay=max(delay,float(e.headers['Retry-After']))
                except ValueError:pass
            if delay>300:raise RuntimeError('long_retry_after') from None
            time.sleep(delay)


def collect(args):
    frozen=args.output/'manifest.json'
    if frozen.exists():
        manifest=json.loads(frozen.read_text())
        for name,info in manifest['files'].items():
            path=args.output/name;assert path.stat().st_size==info['bytes'] and digest(path.read_bytes())==info['sha256']
        print(dumps(dict(status='already_frozen',papers=manifest['papers'],cases=manifest['cases'])));return
    from pypdf import PdfReader
    import pypdf
    root=args.output;root.mkdir(parents=True,exist_ok=True);protocol=json.loads(args.protocol.read_text());assert protocol['papers']==100
    ns={'a':'http://www.w3.org/2005/Atom','x':'http://arxiv.org/schemas/atom'};papers=[];seen=set();feeds={}
    for category in ('cs.LG','cs.CL','cs.CV','cs.DB'):
        url='https://export.arxiv.org/api/query?'+urlencode(dict(search_query='cat:'+category,start=0,max_results=50,sortBy='submittedDate',sortOrder='descending'))
        path=root/'feeds'/(category+'.atom');raw=fetch(url,path,4*1024**2);feeds[category]=dict(url=url,sha256=digest(raw));added=0
        for entry in ET.fromstring(raw).findall('a:entry',ns):
            full_id=entry.findtext('a:id',namespaces=ns).rsplit('/abs/',1)[-1];base=re.sub(r'v\d+$','',full_id)
            if base in seen:continue
            assert re.fullmatch(r'\d{4}\.\d{4,5}(v\d+)?',full_id)
            seen.add(base);added+=1
            papers.append(dict(arxiv_id=full_id,group_id=base,primary_pool=category,title=normalize(entry.findtext('a:title',namespaces=ns)),
                abstract=normalize(entry.findtext('a:summary',namespaces=ns)),authors=[normalize(a.findtext('a:name',namespaces=ns)) for a in entry.findall('a:author',ns)],
                published=entry.findtext('a:published',namespaces=ns),updated=entry.findtext('a:updated',namespaces=ns),doi=entry.findtext('x:doi',namespaces=ns),
                categories=[x.attrib['term'] for x in entry.findall('a:category',ns)],abs_url='https://arxiv.org/abs/'+full_id,pdf_url='https://arxiv.org/pdf/'+full_id))
            if added==25:break
        assert added==25,'insufficient_distinct_category_pool'
    assert len(papers)==100
    ordered=sorted(papers,key=lambda p:digest(('mind-arxiv-governance-v1:'+p['group_id']).encode()));splits={p['group_id']:'dev' if i<20 else 'test' for i,p in enumerate(ordered)}
    rows=[];counts=Counter();licences=Counter();total_bytes=0
    for paper in papers:
        folder=root/'papers'/paper['arxiv_id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'record.json').exists():record=json.loads((folder/'record.json').read_text())
        else:
            errors=[];license_url=None;pdf=None;text='';pages=0
            try:
                page=fetch(paper['abs_url'],folder/'abstract.html',4*1024**2).decode('utf-8',errors='replace')
                links=re.findall(r'href=[\"\x27](https?://(?:creativecommons\.org/(?:licenses|publicdomain)/[^\"\x27<> ]+|arxiv\.org/licenses/[^\"\x27<> ]+))[\"\x27]',page)
                if links:license_url=html.unescape(links[0])
            except Exception as e:errors.append('abstract_'+type(e).__name__)
            try:
                pdf=fetch(paper['pdf_url'],folder/'paper.pdf');assert pdf.startswith(b'%PDF-'),'invalid_pdf_magic'
                reader=PdfReader(folder/'paper.pdf');pages=len(reader.pages)
                if pages>300:raise ValueError('page_budget')
                texts=[p.extract_text() or '' for p in reader.pages];text='\n\n'.join(texts)
                assert len(text.encode())<=16*1024**2,'text_budget'
                write(folder/'text.json',dict(pages=[dict(page=i+1,text=t) for i,t in enumerate(texts)],parser='pypdf',parser_version=pypdf.__version__,layout_gold=False))
            except Exception as e:errors.append('pdf_'+type(e).__name__)
            title_supported=normalize(paper['title']).casefold() in normalize(text).casefold() if text else False
            record=dict(paper,split=splits[paper['group_id']],license_url=license_url,reference_tier='authoritative_source_metadata_and_frozen_policy',
                pdf_status='parsed' if text else 'metadata_only',pages=pages,extracted_chars=len(text),pdf_bytes=len(pdf) if pdf else 0,pdf_sha256=digest(pdf) if pdf else None,
                extracted_title=paper['title'] if title_supported else None,errors=errors,
                rights='Private research copy. Metadata CC0; PDF uses submission license. No public redistribution implied.')
            write(folder/'record.json',record)
        rows.append(record);counts[record['pdf_status']]+=1;licences[record['license_url'] or 'unknown']+=1;total_bytes+=record['pdf_bytes']
        write(root/'status.json',dict(stage='collecting',papers=len(rows),target=100,pdf_parsed=counts['parsed'],metadata_only=counts['metadata_only'],pdf_bytes=total_bytes,updated=time.time()))
    cases=[];references=[]
    for row in rows:
        source={k:row[k] for k in ('arxiv_id','title','authors','doi','license_url')}
        observed=dict(sha256=row['pdf_sha256'] or digest(dumps(source).encode()),manifest_sha256=row['pdf_sha256'] or digest(dumps(source).encode()),
            title=row['extracted_title'] if row['pdf_status']=='parsed' else row['title'],extracted_chars=row['extracted_chars'] or len(row['abstract']),
            document_kind='pdf' if row['pdf_status']=='parsed' else 'metadata')
        for variant in protocol['variants']:
            item=dict(case_id=row['arxiv_id']+':'+variant,group_id=row['group_id'],split=row['split'],variant=variant,input=dict(source=deepcopy(source),observed=deepcopy(observed)))
            if variant=='missing_license':item['input']['source']['license_url']=None
            if variant=='checksum_conflict':item['input']['observed']['manifest_sha256']='0'*64
            if variant=='title_conflict':item['input']['observed']['title']=row['title']+' [controlled metadata conflict]'
            if variant=='empty_extraction':item['input']['observed']['extracted_chars']=0
            cases.append(item);references.append(dict(case_id=item['case_id'],reference=reference(item['input'])))
    for split in ('dev','test'):
        p=root/(split+'.jsonl');p.write_text(''.join(dumps(c)+'\n' for c in cases if c['split']==split))
    (root/'references.jsonl').write_text(''.join(dumps(r)+'\n' for r in references))
    (root/'papers.jsonl').write_text(''.join(dumps(r)+'\n' for r in rows));write(root/'protocol.json',protocol)
    files={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=digest(p.read_bytes())) for p in root.rglob('*') if p.is_file() and p.name not in ('manifest.json','status.json')}
    write(root/'manifest.json',dict(protocol_id=protocol['protocol_id'],papers=100,cases=len(cases),paper_splits=dict(dev=20,test=80),case_splits=dict(dev=100,test=400),
        document_status=dict(counts),license_counts=dict(licences),pdf_bytes=total_bytes,feeds=feeds,created_utc=datetime.now(timezone.utc).isoformat(),
        reference_tier='deterministic source metadata + declared intake policy; no human semantic gold',privacy='private_research',files=files,
        limitations=['Recent category pool, not a representative scholarly benchmark.','Controlled sidecar corruptions; original PDFs are not modified.','PDF parsing is not visual-layout ground truth.','PDF failures remain explicit metadata-only records.','Independent of frozen MyWorld training; no current split modified.']))
    write(root/'status.json',dict(stage='complete',papers=100,target=100,cases=len(cases),pdf_parsed=counts['parsed'],metadata_only=counts['metadata_only'],pdf_bytes=total_bytes,updated=time.time()))


def score(args):
    from mind_json import validate_json_schema
    protocol=json.loads((args.output/'protocol.json').read_text());validate_json_schema(protocol['output_schema'])
    cases=[json.loads(x) for x in (args.output/(args.split+'.jsonl')).read_text().splitlines()];refs={r['case_id']:r['reference'] for r in map(json.loads,(args.output/'references.jsonl').read_text().splitlines())}
    prediction_rows=[json.loads(line) for line in args.predictions.read_text().splitlines()]
    predictions={r['case_id']:r.get('prediction') for r in prediction_rows}
    assert len(predictions)==len(prediction_rows),'duplicate_prediction'
    assert not (set(predictions)-{r['case_id'] for r in cases}),'unknown_prediction'
    c=Counter();by_variant={};groups={}
    for row in cases:
        target=refs[row['case_id']];pred=predictions.get(row['case_id']);c['cases']+=1
        try:validate_json_schema(protocol['output_schema'],pred);valid=True
        except Exception:valid=False
        c['schema_valid']+=valid;exact=valid and pred['record']==target['record'] and set(pred['issues'])==set(target['issues']) and pred['disposition']==target['disposition'];c['case_exact']+=exact
        groups.setdefault(row['group_id'],[]).append(exact)
        if valid:
            c['record_exact']+=pred['record']==target['record'];c['disposition_correct']+=pred['disposition']==target['disposition']
            for f,v in target['record'].items():
                c['field_total']+=1;c['field_exact']+=pred['record'][f]==v
                if v is None:c['null_total']+=1;c['null_false_positive']+=pred['record'][f] is not None
            expected=set(target['issues']);actual=set(pred['issues']);c['issue_tp']+=len(expected&actual);c['issue_fp']+=len(actual-expected);c['issue_fn']+=len(expected-actual)
        else:c['issue_fn']+=len(target['issues']);c['field_total']+=5
        v=by_variant.setdefault(row['variant'],dict(cases=0,exact=0));v['cases']+=1;v['exact']+=exact
    n=c['cases'];precision=c['issue_tp']/max(1,c['issue_tp']+c['issue_fp']);recall=c['issue_tp']/max(1,c['issue_tp']+c['issue_fn'])
    result=dict(split=args.split,counts=dict(c),schema_valid_rate=c['schema_valid']/n,case_exact=c['case_exact']/n,record_exact=c['record_exact']/n,
        field_exact=c['field_exact']/max(1,c['field_total']),disposition_accuracy=c['disposition_correct']/n,issue_precision=precision,issue_recall=recall,
        issue_f1=2*precision*recall/max(1e-12,precision+recall),paper_group_exact=sum(all(v) for v in groups.values())/len(groups),
        missing_value_false_positive_rate=c['null_false_positive']/max(1,c['null_total']),by_variant=by_variant,prediction_coverage=len(predictions)/n)
    write(args.report,result);print(dumps(result))


def graph_bank(args):
    """100existing papers become KG training; new paper ids form held-out pools."""
    from mind_paper import MODULES,FRAMEWORK_SHA256
    root=args.output;root.mkdir(parents=True,exist_ok=False);records=[];seen=set();exclusions=[]
    source=args.source
    for p in sorted((source/'papers').glob('*/record.json')):
        record=json.loads(p.read_text());base=re.sub(r'v\d+$','',record['arxiv_id']);seen.add(base)
        records.append(dict(record=record,split='train',source_record=str(p),record_sha256=digest(p.read_bytes())))
    assert len(records)==100
    ns={'a':'http://www.w3.org/2005/Atom'};fresh=[]
    for category in ('cs.LG','cs.CL','cs.CV','cs.DB'):
        added=0
        for offset in (50,100,150):
            url='https://export.arxiv.org/api/query?'+urlencode(dict(search_query='cat:'+category,start=offset,max_results=50,sortBy='submittedDate',sortOrder='descending'))
            raw=fetch(url,root/'feeds'/(category+'-'+str(offset)+'.atom'),4*1024**2)
            for entry in ET.fromstring(raw).findall('a:entry',ns):
                full=entry.findtext('a:id',namespaces=ns).rsplit('/abs/',1)[-1];base=re.sub(r'v\d+$','',full)
                if base in seen:continue
                seen.add(base);record=dict(arxiv_id=full,title=normalize(entry.findtext('a:title',namespaces=ns)),abstract=normalize(entry.findtext('a:summary',namespaces=ns)),abs_url='https://arxiv.org/abs/'+full,metadata_feed=url,primary_pool=category)
                fresh.append(dict(record=record,record_sha256=digest(dumps(record).encode())));added+=1
                if added==11:break
            if added==11:break
        assert added==11,'insufficient_fresh_category_papers'
    assert len(fresh)==44
    fresh.sort(key=lambda x:digest(('mind-paper-v1:'+x['record']['arxiv_id']).encode()))
    for i,item in enumerate(fresh):item['split']='dev' if i<12 else 'calibration' if i<20 else 'test'
    records+=fresh;queue=[];registry={};hash_splits={};groups=Counter()
    for item in records:
        record=item['record'];base=re.sub(r'v\d+$','',record['arxiv_id']);group='arxiv:'+base;text=record['abstract']
        assert len(text)>=100 and '\x00' not in text and '\ufffd' not in text
        h=digest(text.encode());assert hash_splits.setdefault(h,item['split'])==item['split']
        registry[group]=item['split'];groups[item['split']]+=1
        write(root/'records'/(record['arxiv_id']+'.json'),item)
        for module in MODULES:
            queue.append(dict(id=group+':'+module,group_id=group,document_id=group,split=item['split'],state=dict(text=text),input_sha256=h,task_scope='paper:'+module,
                source=dict(arxiv_id=record['arxiv_id'],view='abstract',observed_scope='abstract',source_record_sha256=item['record_sha256'],url=record['abs_url'],title=record['title'])))
    p=root/'review-queue.jsonl';p.write_text(''.join(dumps(r)+'\n' for r in queue))
    write(root/'split-registry.json',dict(policy='Old100papers training;44new paper identities hash-ranked into12/8/24before annotation; all8modules of a paper stay together.',groups=registry,content_hashes=hash_splits))
    counts=dict(Counter(r['split'] for r in queue));files={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=digest(p.read_bytes())) for p in root.rglob('*') if p.is_file()}
    manifest=dict(protocol_id='mind-paper-source-bank-v1',privacy='private',review_queue_counts=counts,counts=counts,paper_counts=dict(groups),records=len(queue),framework_sha256=FRAMEWORK_SHA256,files=files,
        retired_governance_reference=dict(path=str(source),manifest_sha256=digest((source/'manifest.json').read_bytes()),reason='User authorized KG training on these100papers; earlier20/80governance cohort retired for independent acceptance. Preserve old artifacts.'),
        limitations=['Abstract-only source views, not full PDF parsing.','All automatic annotations are silver.','Fresh arXiv metadata are private research source captures; do not infer redistribution rights.','Framework-defined dimensions outside8text modules are not claimed as trained.'])
    write(root/'manifest.json',manifest);print(dumps(dict(paper_counts=groups,candidate_counts=counts,framework_sha256=FRAMEWORK_SHA256)))


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('collect','score','graph-bank'));p.add_argument('--output',type=Path,required=True);p.add_argument('--protocol',type=Path)
    p.add_argument('--source',type=Path)
    p.add_argument('--split',choices=('dev','test'),default='dev');p.add_argument('--predictions',type=Path);p.add_argument('--report',type=Path)
    args=p.parse_args()
    if args.action=='collect':assert args.protocol;collect(args)
    elif args.action=='graph-bank':assert args.source;graph_bank(args)
    else:assert args.predictions and args.report;score(args)

if __name__=='__main__':main()
