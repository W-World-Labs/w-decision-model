"""Expanded, deduplicated screenshots and simulator-derived consequence labels."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from tetris_game import WIDTH, HEIGHT, SHAPES, STATE, actions, teacher, value, drop, render, question, board_key, features


def record(board,piece,name,seed,root,auxiliary=False):
    q,mapping=question(piece,seed)
    scores={k:value(board,piece,a) for k,a in mapping.items()};best=max(scores.values())
    assert best > -1e5
    weights={k:math.exp(max(-100,(v-best)/.4)) if v > -1e5 else 0 for k,v in scores.items()}
    total=sum(weights.values());gold={'move':{'probabilities':{k:v/total for k,v in weights.items()}}}
    if auxiliary:
        key=random.Random(seed+17).choice(list(mapping));action=mapping[key]
        after,lines,dead=drop(board,piece,action)
        q['effect']={'type':'choice','instructions':f'What happens immediately if you execute placement {key}: rotate clockwise {action[0]*90} degrees, leftmost column {action[1]}, hard-drop?',
            'criteria':{'blocked':'The piece cannot spawn; game over.','clear':'The piece lands and clears at least one row.','lands':'The piece lands without clearing any row.'}}
        gold['effect']='blocked' if dead else 'clear' if lines else 'lands'
        q['holes']={'type':'choice','instructions':f'After executing placement {key}, how does the number of empty cells beneath occupied cells change? Count holes after line removal.',
            'criteria':{'less':'Fewer holes.','same':'Same number of holes, or the piece cannot spawn.','more':'More holes.'}}
        delta=features(after)[1]-features(board)[1]
        gold['holes']='less' if delta<0 else 'more' if delta>0 else 'same'
    image=f'images/{name}.png';render(board,piece).save(root/image)
    return {'id':name,'board':board,'board_key':board_key(board),'piece':piece,'state':STATE,'questions':q,
            'mapping':mapping,'gold':gold,'image':image}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--old-data',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.output;root.mkdir(parents=True,exist_ok=False);(root/'images').mkdir()
    seen=set()
    for split in ('train','dev','test'):
        seen.update(r['board_key'] for r in map(json.loads,(args.old_data/f'{split}.jsonl').read_text().splitlines()))
    manifest={'counts':{},'sha256':{},'excluded_old_boards':len(seen),'soft_target_temperature':.4,
        'dev_seeds':list(range(51001,51013)),'test_seeds':list(range(61001,61033)),
        'dagger_seeds':list(range(71001,71065)),'dev_max_pieces':40,'test_max_pieces':80,
        'selection':'lexicographic development mean lines, mean pieces placed, teacher-tie accuracy',
        'budget':'one G4, max 90 minutes; head-only 120, expanded 300, failure aggregation 300 optimizer steps',
        'split_policy':'disjoint generated episode ranges, exact boards excluded across splits and all old dataset states; rollout seeds disjoint, common early boards may recur',
        'teacher':'unchanged one-step heuristic, simulator consequence labels; not optimal play'}
    for split,count,start in [('train',4096,100000),('dev',256,200000),('test',256,300000)]:
        rows=[];episode=start
        while len(rows)<count:
            rng=random.Random(episode);board=[[0]*WIDTH for _ in range(HEIGHT)]
            for step in range(60):
                piece=rng.choice(list(SHAPES));best=teacher(board,piece)
                if value(board,piece,best)<-1e5:break
                key=board_key(board)
                if step>=2 and key not in seen:
                    seen.add(key);name=f'{split}-{len(rows):05d}'
                    row=record(board,piece,name,episode*100+step,root,auxiliary=split=='train' and len(rows)%2==0)
                    row['episode']=episode;rows.append(row)
                    if len(rows)==count:break
                chance=[0,.1,.25,.5][episode%4]
                action=rng.choice(actions(piece)) if rng.random()<chance else best
                board,_,dead=drop(board,piece,action)
                if dead:break
            episode+=1
            assert episode<start+10000
        p=root/f'{split}.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        manifest['sha256'][split]=hashlib.sha256(p.read_bytes()).hexdigest();manifest['counts'][split]=len(rows)
    manifest['image_sha256']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'images').glob('*.png'))}
    (root/'data-manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest['counts']))


if __name__=='__main__':main()
