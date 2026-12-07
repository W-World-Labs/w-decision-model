"""CPU invariants for game transitions and optional generated data splits."""
import argparse
import json
from pathlib import Path
import random
from tetris_game import SHAPES, WIDTH, HEIGHT, actions, drop, orientations, teacher, board_key


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path)
    args=parser.parse_args()
    board=[[0]*WIDTH for _ in range(HEIGHT)];board[-1]=[1,0,0,0,0,1]
    result,lines,dead=drop(board,'I',(0,1))
    assert lines==1 and not dead and sum(map(sum,result))==0
    full=[[1]*WIDTH for _ in range(HEIGHT)]
    assert drop(full,'O',(0,0))==(full,0,True)
    rng=random.Random(42)
    for piece in SHAPES:
        rotations=orientations(piece)
        assert len({cells for _,cells in rotations})==len(rotations)
        assert all(len(set(cells))==4 for _,cells in rotations)
    for _ in range(20):
        board=[[0]*WIDTH for _ in range(HEIGHT)]
        for _ in range(40):
            piece=rng.choice(list(SHAPES));original=[r[:] for r in board]
            for action in actions(piece):
                result,lines,dead=drop(board,piece,action)
                assert board==original
                assert len(result)==HEIGHT and all(len(r)==WIDTH for r in result)
                if not dead:assert sum(map(sum,result))==sum(map(sum,board))+4-lines*WIDTH
            board,_,dead=drop(board,piece,teacher(board,piece))
            if dead:break
    if args.data:
        seen=set();episodes=set()
        for split in ('train','dev','test'):
            rows=[json.loads(s) for s in (args.data/f'{split}.jsonl').read_text().splitlines()]
            keys={r['board_key'] for r in rows};seeds={r['episode'] for r in rows}
            assert len(keys)==len(rows) and not seen & keys and not episodes & seeds
            for row in rows:
                assert row['board_key']==board_key(row['board'])
                assert tuple(row['mapping'][row['gold']['move']])==teacher(row['board'],row['piece'])
                assert (args.data/row['image']).is_file()
            seen|=keys;episodes|=seeds
    print('TETRIS_CHECK_OK')


if __name__=='__main__':main()
