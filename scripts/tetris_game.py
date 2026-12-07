"""Deterministic 6x10 hard-drop Tetris; screenshot observations, no hidden state to policy.

No hold, next-piece preview, wall kicks, or real-time controls. Actions specify
clockwise orientation and leftmost column, then hard-drop. A fixed heuristic
teacher supplies imitation labels, not an optimal-play oracle.
"""
import hashlib
import json
from pathlib import Path
import random
from PIL import Image, ImageDraw

WIDTH, HEIGHT = 6, 10
SHAPES = {
    'I': [(0,0),(1,0),(2,0),(3,0)], 'O': [(0,0),(1,0),(0,1),(1,1)],
    'T': [(1,0),(0,1),(1,1),(2,1)], 'S': [(1,0),(2,0),(0,1),(1,1)],
    'Z': [(0,0),(1,0),(1,1),(2,1)], 'J': [(0,0),(0,1),(1,1),(2,1)],
    'L': [(2,0),(0,1),(1,1),(2,1)],
}
STATE = ('Play the screenshot-only 6-column, 10-row Tetris game. The cyan shape in the right '
         'preview is the current piece in its original orientation. Gray cells are occupied. '
         'Choose its clockwise rotation and leftmost column, then it will hard-drop. '
         'Clear lines, avoid holes and keep the stack low. Column labels start at zero. '
         'No hold, wall kicks, or next-piece preview are available.')


def orientations(piece):
    result = []; cells = SHAPES[piece]
    for turn in range(4):
        normalized = tuple(sorted(cells))
        if normalized not in [v for _,v in result]:
            result.append((turn, normalized))
        cells = [(-y,x) for x,y in cells]
        mx,my = min(x for x,y in cells),min(y for x,y in cells)
        cells = [(x-mx,y-my) for x,y in cells]
    return result


def actions(piece):
    return [(turn,x) for turn,cells in orientations(piece)
            for x in range(WIDTH-max(a for a,b in cells))]


def drop(board, piece, action):
    turn,left = action
    cells = dict(orientations(piece))[turn]
    def fits(top):
        return all(0 <= left+x < WIDTH and 0 <= top+y < HEIGHT and not board[top+y][left+x]
                   for x,y in cells)
    if not fits(0):
        return [r[:] for r in board], 0, True
    top = 0
    while fits(top+1): top += 1
    result = [r[:] for r in board]
    for x,y in cells: result[top+y][left+x] = 1
    kept = [r for r in result if not all(r)]
    cleared = HEIGHT-len(kept)
    return [[0]*WIDTH for _ in range(cleared)]+kept, cleared, False


def features(board):
    heights, holes = [], 0
    for x in range(WIDTH):
        top = next((y for y in range(HEIGHT) if board[y][x]), HEIGHT)
        heights.append(HEIGHT-top)
        holes += sum(not board[y][x] for y in range(top,HEIGHT))
    return sum(heights),holes,sum(abs(a-b) for a,b in zip(heights,heights[1:]))


def value(board, piece, action):
    after,lines,dead = drop(board,piece,action)
    if dead:return -1e6
    height,holes,bump = features(after)
    return -.51066*height + .760666*lines - .35663*holes - .184483*bump


def teacher(board,piece):
    options = actions(piece)
    return max(options,key=lambda a:value(board,piece,a))


def render(board,piece):
    im = Image.new('RGB',(336,392),(245,247,250)); d = ImageDraw.Draw(im)
    d.text((12,8),'TETRIS 6 x 10',fill='black')
    cell,ox,oy = 28,14,54
    for x in range(WIDTH): d.text((ox+x*cell+10,35),str(x),fill='black')
    for y,row in enumerate(board):
        for x,on in enumerate(row):
            box=(ox+x*cell,oy+y*cell,ox+(x+1)*cell-1,oy+(y+1)*cell-1)
            d.rectangle(box,fill=(70,80,95) if on else (225,232,240),outline=(150,160,175))
    d.text((200,55),'CURRENT PIECE',fill='black')
    for x,y in SHAPES[piece]:
        d.rectangle((200+x*28,85+y*28,226+x*28,111+y*28),fill=(0,175,210),outline=(0,90,130))
    d.text((12,350),'Rotate, select column, hard-drop.',fill='black')
    return im


def question(piece, permutation_seed):
    candidates = actions(piece); random.Random(permutation_seed).shuffle(candidates)
    mapping = {f'a{i:02d}':a for i,a in enumerate(candidates)}
    return {'move': {'type':'choice','instructions':'Choose the best placement for the current pictured piece.',
        'criteria':{k:f'Rotate clockwise {a[0]*90} degrees; leftmost column {a[1]}; hard-drop.'
                    for k,a in mapping.items()}}},mapping


def board_key(board):
    return hashlib.sha256(json.dumps(board,separators=(',',':')).encode()).hexdigest()


def prepare(output):
    output.mkdir(parents=True,exist_ok=False)
    (output/'images').mkdir()
    seen = set(); hashes = {}; counts = {}; labels = {}
    # Exclude all duplicate board layouts across splits, regardless of current piece.
    for split,count,start in [('train',768,10000),('dev',64,20000),('test',96,30000)]:
        rows = []; episode = start
        while len(rows)<count:
            rng=random.Random(episode); board=[[0]*WIDTH for _ in range(HEIGHT)]
            for step in range(40):
                piece=rng.choice(list(SHAPES)); key=board_key(board)
                best=teacher(board,piece)
                if value(board,piece,best)<-1e5:break
                if step>=3 and key not in seen:
                    seen.add(key); name=f'{split}-{len(rows):04d}'
                    q,mapping=question(piece,episode*100+step)
                    gold=next(k for k,a in mapping.items() if a==best)
                    image=f'images/{name}.png';render(board,piece).save(output/image)
                    rows.append({'id':name,'episode':episode,'board_key':key,'board':board,
                        'piece':piece,'state':STATE,'questions':q,'gold':{'move':gold},
                        'image':image,'mapping':mapping})
                    labels[gold]=labels.get(gold,0)+1
                    if len(rows)==count:break
                selected=rng.choice(actions(piece)) if rng.random()<.15 else best
                board,_,dead=drop(board,piece,selected)
                if dead:break
            episode+=1
            if episode>=start+5000:raise RuntimeError('Insufficient unique boards')
        path=output/f'{split}.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        hashes[split]=hashlib.sha256(path.read_bytes()).hexdigest();counts[split]=len(rows)
    manifest={'counts':counts,'sha256':hashes,'image_sha256':{
        str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((output/'images').glob('*.png'))},
        'split_policy':'disjoint generation episode ranges and exact board layouts across train/dev/test',
        'rollout_seeds':[40001,40002,40003,40004,40005,40006,40007,40008],
        'max_pieces':40,'teacher':'fixed one-step height/holes/bumpiness/line-clear heuristic; not optimal play',
        'scope':'simplified 6x10 hard-drop Tetris, IID synthetic pilot; no standard benchmark claim',
        'candidate_order':'deterministically shuffled per state; opaque action IDs',
        'input':'screenshot plus static rules and candidate placements; board array and piece name withheld'}
    (output/'data-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(counts))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    prepare(parser.parse_args().output)
