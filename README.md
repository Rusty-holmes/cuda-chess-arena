# CUDA Chess Arena

Two independent chess agents compete in standard chess. The referee uses `python-chess` for legal move generation, check/checkmate, castling, en passant, promotion and draw rules. Each agent sends all legal candidate moves to a CUDA kernel; one GPU thread scores each candidate for captures, promotions, checks and central activity. The agent returns its highest-scoring legal move. The Python referee validates the move, updates the board and prints an 8×8 board after every turn.

## Run

```powershell
python -m pip install -r requirements.txt
python play.py --backend auto
```

By default both contestants use device 0, which lets the demo run on a single-GPU machine. On a two-GPU machine assign separate devices:

```powershell
python play.py --white-device 0 --black-device 1 --backend cuda --pause 0.4
```

`auto` uses the CUDA shared library when it exists and works, then falls back to the same scoring formula on CPU. `cpu` forces the fallback. To require CUDA, use `--backend cuda`.

Build the evaluator with the NVIDIA CUDA Toolkit installed:

```powershell
./build_cuda.ps1
```

The output library is `build/chess_eval.dll` on Windows. White and Black are persistent Python threads. Each waits for its turn lock file, reads the latest FEN, scores candidates on its configured GPU, writes its move, and removes its lock. The referee applies the move and creates the opponent’s lock. One GPU works by assigning device 0 to both threads; use separate IDs when two GPUs are available. The kernel is intentionally a move ranker, not a full chess search engine. It is legal because candidates come from the rules library, but it is strategically simple and can be beaten by stronger chess engines.

## Architecture

```text
Board / referee (CPU, python-chess)
  ├─ turn lock -> White thread -> CUDA device N -> scores -> UCI move
  ├─ validate + apply + render -> write next FEN + opponent lock
  └─ turn lock -> Black thread -> CUDA device M -> scores -> UCI move
```

Each player thread is persistent, and the lock file makes the turn handoff visible and easy to inspect. The two device IDs can be the same or different.

## Project deliverables

- `cuda/chess_eval.cu`: CUDA kernel, one thread per candidate move.
- `chess_agent.py`: worker protocol and CPU fallback.
- `play.py`: two lock-file coordinated agent threads, game loop, move validation, board visualization and result.
- `presentation.mp4`: short silent visual presentation and board demonstration.
- `presentation.md`: short recording script covering the three grading categories.
- `demo.txt`: sample game transcript.
