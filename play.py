"""Chess Arena: two persistent agent threads coordinate through turn lock files."""
import argparse, json, tempfile, threading, time
from pathlib import Path
import chess
from chess_agent import select_move

UNICODE={chess.Piece.from_symbol(c):c for c in 'KQRBNPkqrbnp'}
def show(board,ply):
    print(f'\nPly {ply}  |  White: CUDA Agent A  vs  Black: CUDA Agent B')
    print('  +-----------------+')
    for rank in range(7,-1,-1): print(f'{rank+1} | '+' '.join(UNICODE.get(board.piece_at(chess.square(file,rank)),'.') for file in range(8))+' |')
    print('  +-----------------+\n    a b c d e f g h\n')
def atomic_json(path, data):
    temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(data),encoding='utf-8'); temp.replace(path)
def agent_thread(side,device,backend,lockdir,ready,results,stop):
    token=lockdir/f'{side}.lock'; position=lockdir/'position.json'
    while not stop.is_set():
        if not token.exists(): stop.wait(0.01); continue
        try:
            fen=json.loads(position.read_text(encoding='utf-8'))['fen']
            results[side]=select_move(fen,device,backend)
        except Exception as exc:
            results[side]={'error':str(exc)}
        finally:
            token.unlink(missing_ok=True); ready.set()
def main():
    p=argparse.ArgumentParser(description='Play chess between two CUDA move-scoring agents in lock-file coordinated threads.')
    p.add_argument('--white-device',type=int,default=0); p.add_argument('--black-device',type=int,default=0)
    p.add_argument('--backend',choices=['auto','cuda','cpu'],default='auto'); p.add_argument('--max-plies',type=int,default=120)
    p.add_argument('--pause',type=float,default=0.0,help='seconds between moves for presentation'); a=p.parse_args()
    board=chess.Board(); ply=0; ready=threading.Event(); stop=threading.Event(); results={}
    with tempfile.TemporaryDirectory(prefix='cuda-chess-locks-') as temp:
        locks=Path(temp); atomic_json(locks/'position.json',{'fen':board.fen()})
        workers=[threading.Thread(target=agent_thread,args=('white',a.white_device,a.backend,locks,ready,results,stop),name='GPU-Agent-White',daemon=True),
                 threading.Thread(target=agent_thread,args=('black',a.black_device,a.backend,locks,ready,results,stop),name='GPU-Agent-Black',daemon=True)]
        for worker in workers: worker.start()
        show(board,0)
        try:
            while not board.is_game_over() and ply<a.max_plies:
                side='white' if board.turn else 'black'; label='White' if board.turn else 'Black'; dev=a.white_device if board.turn else a.black_device
                ready.clear(); atomic_json(locks/'position.json',{'fen':board.fen()}); (locks/f'{side}.lock').touch(exist_ok=False)
                if not ready.wait(timeout=120): raise TimeoutError(f'{label} agent did not return a move')
                info=results.pop(side)
                if 'error' in info: raise RuntimeError(f'{label} agent failed: {info["error"]}')
                move=chess.Move.from_uci(info['move'])
                if move not in board.legal_moves: raise RuntimeError(f'{label} worker returned illegal move {move}')
                san=board.san(move); board.push(move); ply+=1
                print(f'{label} plays {san} ({move.uci()}) | {info["backend"].upper()} | legal choices: {info["legal_moves"]} | device {dev}')
                show(board,ply)
                if a.pause: time.sleep(a.pause)
        finally:
            stop.set()
            for worker in workers: worker.join(timeout=2)
    outcome=board.outcome(claim_draw=True)
    print('Result:',board.result(claim_draw=True),'-',outcome.termination.name if outcome else 'move limit reached')
    print('PGN/FEN final position:',board.fen())
if __name__=='__main__': main()
