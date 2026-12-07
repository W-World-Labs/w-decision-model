"""Post-hoc raw-value diagnostic over saved outputs; no inference or repairs.

Separates value matching from the required evidence-object interface. Primary
strict schema/span scores stay untouched. Exact raw strings only: no aliases,
null-string conversion, date normalization, evidence or occurrence checks.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil

from mind_data import FIELDS, compact, load, sha

MISSING=object()


def score(rows, predictions, pointer):
    by_id={p['id']:p for p in predictions};assert len(by_id)==len(predictions)
    assert set(by_id)<={r['id'] for r in rows}
    counts=Counter()
    for row in rows:
        p=by_id.get(row['id'],{});obj=None
        if pointer:
            pred=p.get('prediction')
            if isinstance(pred,dict) and isinstance(pred.get('spans'),dict):
                obj={'status':pred.get('status',MISSING)}
                for f in FIELDS:
                    span=pred['spans'].get(f,MISSING)
                    if span is None:obj[f]=None
                    elif isinstance(span,dict):obj[f]=span.get('quote',MISSING)
        else:
            try:obj=json.loads(p.get('raw_output',''))
            except (ValueError,TypeError):pass
        valid=isinstance(obj,dict);counts['records']+=1;counts['invalid_json_or_missing']+=not valid
        status_ok=bool(valid and obj.get('status')==row['target']['status'])
        counts['status_correct']+=status_ok;complete=status_ok
        for f in FIELDS:
            value=obj.get(f,MISSING) if valid else MISSING
            if isinstance(value,dict):value=value.get('value',MISSING)
            well_typed=value is None or isinstance(value,str) and bool(value)
            counts['invalid_fields']+=not well_typed
            gold=row['spans'][f];gold=None if gold is None else gold['quote']
            equal=bool(well_typed and value==gold);counts['field_exact']+=equal
            counts[f+':exact']+=equal;complete=complete and equal
            if gold is not None:
                counts['tp' if equal else 'fn']+=1;counts[f+(':tp' if equal else ':fn')]+=1
            if value is not MISSING and value is not None and not equal:
                counts['fp']+=1;counts[f+':fp']+=1
            if isinstance(value,str):
                counts['emitted_string_fields']+=1
                counts['strings_absent_from_source']+=not value or value not in row['state']['text']
        counts['record_exact']+=complete
    tp,fp,fn=(counts[k] for k in ('tp','fp','fn'));n=counts['records']
    return dict(counts=dict(counts),status_accuracy=counts['status_correct']/n,
        value_precision=tp/(tp+fp) if tp+fp else None,value_recall=tp/(tp+fn) if tp+fn else None,
        value_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        record_exact=counts['record_exact']/n)


def main(args):
    os.umask(0o077);args.output.mkdir(parents=True,exist_ok=False)
    result=dict(protocol_id='mind-posthoc-raw-value-diagnostic-v1',run=str(args.run),
        scope='Post-hoc diagnostic on stored outputs. Ignores evidence formatting and span occurrence; NOT the primary evidence-valid task score.',
        matching='Exact raw string or JSON null. No synonym/date/null-string normalization; missing fields fail.',
        implementation_sha256=sha(Path(__file__)),inputs={},results={})
    for split in ('dev','test'):
        source=args.run/'data'/(split+'.jsonl');rows=load(source);result['inputs'][str(source)]=sha(source)
        for name in ('original','trained-generation','trained-pointer'):
            path=args.run/(name+'-'+split)/'predictions.jsonl'
            assert path.is_file(),'run_has_not_finished'
            result['inputs'][str(path)]=sha(path)
            result['results'][name+'-'+split]=score(rows,load(path),name=='trained-pointer')
    (args.output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    shutil.copyfile(Path(__file__),args.output/'score_mind_values.py')
    print('RAW_VALUE_DIAGNOSTIC_COMPLETE',compact(result['results']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
