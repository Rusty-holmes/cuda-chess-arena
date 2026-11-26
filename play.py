"""Chess Arena: two independent GPU-agent workers and a human-readable referee."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import chess
ROOT=Path(__file__).resolve().parent
UNICODE={chess.Piece.from_symbol(c):c for c in 'KQRBNPkqrbnp'}
def show(board,ply):
    print(f'\nPly {ply}  |  White: CUDA Agent A  vs  Black: CUDA Agent B')
    print('  +-----------------+')
    for rank in range(7,-1,-1):
        print(f'{rank+1} | '+' '.join(UNICODE.get(board.piece_at(chess.square(file,rank)),'.') for file in range(8))+' |')
    print('  +-----------------+\n    a b c d e f g h\n')
def ask_agent(board,device,backend):
    cmd=[sys.executable,str(ROOT/'chess_agent.py'),'--fen',board.fen(),'--device',str(device),'--backend',backend]
    result=subprocess.run(cmd,capture_output=True,text=True,check=True)
    return json.loads(result.stdout)
def main():
    p=argparse.ArgumentParser(description='Play chess between two CUDA move-scoring agents.')
    p.add_argument('--white-device',type=int,default=0); p.add_argument('--black-device',type=int,default=0)
    p.add_argument('--backend',choices=['auto','cuda','cpu'],default='auto'); p.add_argument('--max-plies',type=int,default=120)
    p.add_argument('--pause',type=float,default=0.0,help='seconds between moves for presentation')
    a=p.parse_args(); board=chess.Board(); show(board,0); ply=0
    while not board.is_game_over() and ply<a.max_plies:
        side='White' if board.turn else 'Black'; dev=a.white_device if board.turn else a.black_device
        info=ask_agent(board,dev,a.backend); move=chess.Move.from_uci(info['move'])
        if move not in board.legal_moves: raise RuntimeError(f'{side} worker returned illegal move {move}')
        san=board.san(move); board.push(move); ply+=1
        print(f'{side} plays {san} ({move.uci()}) | {info["backend"].upper()} | legal choices: {info["legal_moves"]} | device {dev}')
        show(board,ply)
        if a.pause: time.sleep(a.pause)
    print('Result:',board.result(claim_draw=True),'-',board.outcome(claim_draw=True).termination.name if board.outcome(claim_draw=True) else 'move limit reached')
    print('PGN/FEN final position:',board.fen())
if __name__=='__main__': main()
