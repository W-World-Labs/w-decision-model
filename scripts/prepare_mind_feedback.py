"""Private read-only label/engineering feedback queues. Never feeds test into train."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def compact(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--run',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    identity=json.loads((args.job/'review-identity.json').read_text());queue={r['id']:r for r in map(json.loads,(args.job/'input/review-queue.jsonl').read_text().splitlines())}
    counts=Counter();train_review=[];engineering=[];dev_diagnostics=[]
    for path in sorted((args.job/'annotations').glob('*.json')):
        record=json.loads(path.read_text());expected=record.pop('record_sha256');assert hashlib.sha256(compact(record).encode()).hexdigest()==expected
        row=queue[record['id']];assert row['input_sha256']==record['input_sha256'] and row['split']==record['split']
        reason=record.get('reason','accepted');counts[row['split']+':'+reason]+=1
        # Test/calibration targets never enter curriculum, repair prompts or relabel queues.
        if row['split'] not in ('train','dev') or reason=='accepted':continue
        item=dict(id=row['id'],group_id=row['group_id'],split=row['split'],input_sha256=row['input_sha256'],source_record=str(path),reason=reason,
            label_tier='model-reviewed-silver',proposed_target=None,adjudication='unresolved',source_annotation_sha256=expected)
        if reason.startswith('student_'):
            item['route']='engineering_compatibility';item['may_relabel_for_this_reason']=False;engineering.append(item)
        elif row['split']=='train':
            item['route']='training_annotation_review';item['content']=row['state']['text'];item['task']=identity['config']['task'];train_review.append(item)
        else:item['route']='dev_diagnostic_only';dev_diagnostics.append(item)
    if args.run:
        data=args.job/'student';rows={r['id']:r for r in map(json.loads,(data/'dev.jsonl').read_text().splitlines())}
        for mode in ('pointer','generation'):
            path=args.run/('trained-'+mode+'-dev')/'predictions.jsonl'
            if not path.exists():continue
            for prediction in map(json.loads,path.read_text().splitlines()):
                row=rows[prediction['id']];guess=prediction.get('prediction');reasons=[]
                if guess is None:reasons.append('invalid_generation')
                else:
                    if guess.get('status')!=row['target']['status']:reasons.append('status_disagreement')
                    for field in ('actor','date','place'):
                        value=guess.get('spans',{}).get(field);accepted=row.get('accepted_spans',{}).get(field,[])
                        if row['spans'][field] is None and value is not None:reasons.append(field+':null_false_positive')
                        elif row['spans'][field] is not None and value not in accepted:reasons.append(field+':span_disagreement')
                if reasons:dev_diagnostics.append(dict(id=row['id'],group_id=row['group_id'],split='dev',route='model_dev_diagnostic_only',mode=mode,
                    reasons=reasons,adjudication='model_reference_disagreement_not_proven_label_error',may_feed_training=False))
    files={}
    for name,rows in (('train-review.jsonl',train_review),('engineering.jsonl',engineering),('dev-diagnostics.jsonl',dev_diagnostics)):
        path=args.output/name;path.write_text(''.join(compact(r)+'\n' for r in rows));files[name]=dict(records=len(rows),sha256=sha(path))
    result=dict(protocol_id='mind-feedback-v1',privacy='private',created_from_identity_sha256=sha(args.job/'review-identity.json'),counts=dict(counts),files=files,
        training_mutated=False,api_calls_started=0,calibration_test_feedback_exported=False,
        rules=['Training review queue contains only original train groups.','Student compatibility failures route to engineering, not semantic relabeling.',
               'Dev errors are diagnostic only; no dev/test targets are copied into train.','Disagreement is not human gold or proof of a wrong label.','Relabeling requires a new frozen task/annotation version and budget, never overwrite accepted labels.'])
    (args.output/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(compact({k:v for k,v in result.items() if k!='counts'}))

if __name__=='__main__':main()
