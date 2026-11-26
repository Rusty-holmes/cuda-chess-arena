"""A move-selection worker. Receives a FEN and returns one UCI move."""
import argparse, ctypes, json, os, random, sys
import chess
VALUES={chess.PAWN:100,chess.KNIGHT:320,chess.BISHOP:330,chess.ROOK:500,chess.QUEEN:900,chess.KING:20000}
def features(board, moves):
    packed=[]
    for m in moves:
        captured=board.piece_at(m.to_square)
        # En passant captures the pawn on the adjacent square.
        if board.is_en_passant(m): captured=chess.Piece(chess.PAWN,not board.turn)
        promoted=chess.Piece(m.promotion,board.turn) if m.promotion else None
        gives_check=board.gives_check(m)
        packed.append((m.from_square,m.to_square,VALUES[captured.piece_type] if captured else 0,
          VALUES[promoted.piece_type]-100 if promoted else 0,int(gives_check)))
    return packed
def select_move(fen, device=0, backend="auto"):
    """Score all legal moves and return the chosen UCI move plus metadata."""
    b=chess.Board(fen); moves=list(b.legal_moves)
    if not moves: return {"move":None,"backend":"none","legal_moves":0,"device":device}
    feats=features(b,moves); scores=None; actual_backend="cpu"
    libpath=os.path.join(os.path.dirname(__file__),'build','chess_eval.dll' if os.name=='nt' else 'libchess_eval.so')
    if backend!='cpu' and os.path.exists(libpath):
        try:
            lib=ctypes.CDLL(libpath); fn=lib.evaluate_moves
            fn.argtypes=[ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_float),ctypes.c_int,ctypes.c_int]
            flat=(ctypes.c_int*(len(feats)*5))(*[v for row in feats for v in row]); out=(ctypes.c_float*len(feats))()
            err=fn(flat,out,len(feats),device)
            if err==0: scores=list(out); actual_backend='cuda'
            elif backend=='cuda': raise RuntimeError(f'CUDA evaluator failed with code {err}')
        except Exception:
            if backend=='cuda': raise
    if scores is None:
        scores=[row[2]+0.8*row[3]+0.65*row[4]+(3.5-(abs(m.to_square%8-3)+abs(m.to_square//8-3))*0.5)*0.12 for m,row in zip(moves,feats)]
    best=max(range(len(moves)),key=lambda i:(scores[i],-i))
    return {"move":moves[best].uci(),"backend":actual_backend,"legal_moves":len(moves),"device":device}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--fen',required=True); p.add_argument('--device',type=int,default=0); p.add_argument('--backend',choices=['auto','cuda','cpu'],default='auto'); a=p.parse_args()
    print(json.dumps(select_move(a.fen,a.device,a.backend)))
if __name__=='__main__': main()
