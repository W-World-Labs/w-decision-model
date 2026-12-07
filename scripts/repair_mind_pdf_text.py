"""Retry structurally failed paper extraction without modifying PDFs or first pass."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pdfminer
from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--papers',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);results={};counts=Counter()
    for line in (args.papers/'papers.jsonl').read_text().splitlines():
        record=json.loads(line);folder=args.papers/'papers'/record['arxiv_id'];original=json.loads((folder/'text.json').read_text())
        before='\n\n'.join(page['text'] for page in original['pages'])
        if '\x00' not in before and before.strip():continue
        pdf=folder/'paper.pdf';assert sha(pdf)==record['pdf_sha256']
        pages=[dict(page=i+1,text=''.join(item.get_text() for item in page if isinstance(item,LTTextContainer)))
               for i,page in enumerate(extract_pages(pdf))]
        after='\n\n'.join(page['text'] for page in pages);ratio=len(after)/max(1,len(before))
        checks=dict(page_count=len(pages)==len(original['pages']),nonempty=bool(after.strip()),no_nul='\x00' not in after,
            no_replacement_character='\ufffd' not in after,character_scale=.7<=ratio<=1.3)
        accepted=all(checks.values());name=record['arxiv_id']+'.json';path=args.output/name
        write(path,dict(pages=pages,parser='pdfminer.six',parser_version=pdfminer.__version__,source_pdf_sha256=record['pdf_sha256'],
            primary_text_sha256=sha(folder/'text.json'),checks=checks,accepted=accepted,semantic_gold=False))
        results[record['arxiv_id']]=dict(file=name,sha256=sha(path),accepted=accepted,checks=checks,
            primary_nul_count=before.count('\x00'),fallback_nul_count=after.count('\x00'),character_ratio=ratio)
        counts['attempted']+=1;counts['accepted' if accepted else 'still_quarantined']+=1
    write(args.output/'manifest.json',dict(protocol_id='mind-pdf-text-repair-v2',parent_manifest_sha256=sha(args.papers/'manifest.json'),counts=dict(counts),records=results,
        rule='Accept fallback only if page count matches, no NUL/replacement glyph, nonempty and 0.7-1.3 character ratio. Structural check, not semantic/layout ground truth.',
        source_mutated=False,parser='pdfminer.six',parser_version=pdfminer.__version__))
    print(json.dumps(dict(counts)))

if __name__=='__main__':main()
