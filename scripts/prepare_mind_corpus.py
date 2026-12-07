"""Non-destructive news + paper cleaning corpus; annotation quality is separate."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata


def compact(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def text_sha(text):return hashlib.sha256(text.encode()).hexdigest()


def clean_text(text):
    operations=[];value=text
    for name,transform in (
        ('newlines',lambda s:s.replace('\r\n','\n').replace('\r','\n')),
        ('leading_bom',lambda s:s[1:] if s.startswith('\ufeff') else s),
        ('unicode_nfc',lambda s:unicodedata.normalize('NFC',s)),
        ('trailing_horizontal_space',lambda s:re.sub(r'[ \t]+(?=\n|$)','',s)),
        ('repeated_blank_lines',lambda s:re.sub(r'\n{3,}','\n\n',s)),
    ):
        updated=transform(value)
        if updated!=value:operations.append(name)
        value=updated
    return value,operations


def main():
    p=argparse.ArgumentParser();p.add_argument('--news-job',type=Path,required=True);p.add_argument('--papers',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--paper-repairs',type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    paper_manifest=json.loads((args.papers/'manifest.json').read_text());assert paper_manifest['papers']==100
    records=[];counts=Counter();fingerprints={};duplicates=[]
    repairs=json.loads((args.paper_repairs/'manifest.json').read_text()) if args.paper_repairs else None
    if repairs:assert repairs['parent_manifest_sha256']==sha(args.papers/'manifest.json')
    def add(record):
        flags=record['structural_flags'];text=record['content']
        if not text.strip():flags.append('empty_content')
        if '\x00' in text:flags.append('nul_character')
        record['content_sha256']=text_sha(text)
        cleaned,operations=clean_text(text)
        assert clean_text(cleaned)[0]==cleaned,'non_idempotent_cleaner'
        record.update(cleaned_text=cleaned,cleaned_text_sha256=text_sha(cleaned),cleaning_operations=operations,
            cleaner_version='plain-text-minimal-v1',old_annotation_offsets_apply_to='content_only',cleaned_text_requires_new_evidence_alignment=True)
        counts['cleaner:changed_records']+=bool(operations)
        for operation in operations:counts['cleaner:'+operation]+=1
        normalized=' '.join(unicodedata.normalize('NFC',text).split());key=text_sha(normalized)
        record['normalized_fingerprint']=key;record['normalization_applied_to_content']=False
        if key in fingerprints:
            previous=fingerprints[key];record['duplicate_of']=previous['id'];duplicates.append(dict(id=record['id'],duplicate_of=previous['id'],cross_split=record['split']!=previous['split']))
        else:fingerprints[key]=record
        record['cleaning_status']='quarantine' if flags else 'ready'
        record['eligible_for_training']=False # A source corpus is not an approved task-specific training export.
        counts[record['family']+':records']+=1;counts[record['family']+':'+record['cleaning_status']]+=1
        counts['annotation:'+record['annotation_status']]+=1
        for flag in flags:counts['structural:'+flag]+=1
        records.append(record)
    news_queue=args.news_job/'input/review-queue.jsonl'
    for line in news_queue.read_text().splitlines():
        row=json.loads(line);text=row['state']['text'];flags=[]
        if text_sha(text)!=row['input_sha256']:flags.append('source_checksum_mismatch')
        annotation_path=args.news_job/'annotations'/(text_sha(row['id'])+'.json')
        annotation=json.loads(annotation_path.read_text());expected=annotation.pop('record_sha256');assert text_sha(compact(annotation))==expected
        if not row['source'].get('title'):flags.append('missing_title')
        add(dict(id='news:'+row['id'],family='news',group_id='news:'+row['group_id'],split=row['split'],content=text,
            source=dict(queue=str(news_queue),record_id=row['id'],input_sha256=row['input_sha256']),artifact_refs=[],
            structural_flags=flags,annotation_status='accepted_silver' if annotation['training_eligible'] else 'review_not_passed',
            annotation_reason=annotation.get('reason'),annotation_ref=str(annotation_path),label_tier='model-reviewed-silver',rights='private MyWorld source; no redistribution permission inferred'))
    for line in (args.papers/'papers.jsonl').read_text().splitlines():
        paper=json.loads(line);folder=args.papers/'papers'/paper['arxiv_id'];flags=[]
        if paper['pdf_status']=='parsed':
            pdf=folder/'paper.pdf';parsed=json.loads((folder/'text.json').read_text());text='\n\n'.join(p['text'] for p in parsed['pages'])
            if sha(pdf)!=paper['pdf_sha256']:flags.append('source_checksum_mismatch')
            if len(text)!=paper['extracted_chars']:flags.append('extracted_text_mismatch')
            artifacts=[dict(path=str(pdf),sha256=paper['pdf_sha256'],media_type='application/pdf'),dict(path=str(folder/'text.json'),sha256=sha(folder/'text.json'),media_type='application/json')]
            repair=repairs['records'].get(paper['arxiv_id']) if repairs else None
            if repair and repair['accepted']:
                path=args.paper_repairs/repair['file'];assert sha(path)==repair['sha256']
                parsed=json.loads(path.read_text());text='\n\n'.join(p['text'] for p in parsed['pages'])
                artifacts.append(dict(path=str(path),sha256=repair['sha256'],media_type='application/json',role='accepted_structural_reparse'))
                counts['parser:repaired_records']+=1
        else:
            text=paper['title']+'\n\n'+paper['abstract'];artifacts=[];flags.append('pdf_unavailable_or_parse_failed')
        add(dict(id='arxiv:'+paper['arxiv_id'],family='arxiv',group_id='arxiv:'+paper['group_id'],split=paper['split'],content=text,
            source=dict(url=paper['abs_url'],version=paper['arxiv_id'],record_ref=str(folder/'record.json')),artifact_refs=artifacts,
            structural_flags=flags,annotation_status='not_semantically_annotated',annotation_reason=None,label_tier='source_metadata_only',
            license_url=paper['license_url'],rights=paper['rights']))
    assert counts['news:records']==1000 and counts['arxiv:records']==100 and len({r['id'] for r in records})==1100
    for name,rows in (('records.jsonl',records),('quarantine.jsonl',[r for r in records if r['cleaning_status']=='quarantine'])):
        (args.output/name).write_text(''.join(compact(row)+'\n' for row in rows))
    result=dict(protocol_id='mind-cleaning-corpus-v1',privacy='private',raw_documents=1100,news_documents=1000,paper_documents=100,counts=dict(counts),
        exact_normalized_duplicates=len(duplicates),cross_split_duplicates=sum(r['cross_split'] for r in duplicates),duplicates=duplicates,
        split_counts=dict(Counter(r['family']+':'+r['split'] for r in records)),raw_source_mutated=False,training_partitions_mutated=False,
        provenance=dict(news_queue_sha256=sha(news_queue),news_identity_sha256=sha(args.news_job/'review-identity.json'),papers_manifest_sha256=sha(args.papers/'manifest.json')),
        files={name:dict(bytes=(args.output/name).stat().st_size,sha256=sha(args.output/name)) for name in ('records.jsonl','quarantine.jsonl')},
        rules=['Keep original artifacts and exact selected parser text; duplicate fingerprints never rewrite raw content.',
               'A separately hashed cleaned_text view normalizes newlines/NFC/line-end spaces/blank runs; it never replaces original artifacts or reuses old span offsets.',
               'Structural validity, annotation agreement, student compatibility and model quality have separate denominators.',
               'Quarantine preserves records/artifact references; it does not delete raw observations.',
               'Source corpus is not a Mind training export; task-specific schema/label/split checks are still required.',
               'Metadata-only paper fallback is explicit, not counted as PDF parsing success.',
               'Exact whitespace/NFC fingerprints are not exhaustive semantic deduplication.'])
    if args.paper_repairs:result['provenance']['paper_repair_manifest_sha256']=sha(args.paper_repairs/'manifest.json')
    (args.output/'audit-report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(compact({k:v for k,v in result.items() if k not in ('duplicates','rules','files','provenance')}))

if __name__=='__main__':main()
