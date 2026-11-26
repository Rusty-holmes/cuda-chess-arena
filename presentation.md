# CUDA Chess Arena — 3-minute presentation script

## Slide 1 — Project description (0:00–0:35)

“CUDA Chess Arena is a standard chess match between two independently launched computer agents. White and Black can be assigned to separate NVIDIA GPUs. On a single-GPU machine, both agents can use device zero, or the program can fall back to CPU scoring so the game and visualization remain runnable. The referee maintains the board and enforces all chess rules.”

## Slide 2 — Code and one move (0:35–1:40)

“`play.py` runs two persistent Python threads, one for White and one for Black. The referee writes the current FEN and creates that side’s turn lock file. The active thread reads the lock and position, then `chess_agent.py` converts every legal move into five features: source square, destination square, captured-piece value, promotion value, and whether it gives check. In `cuda/chess_eval.cu`, one CUDA thread scores each candidate in parallel. Captures and promotions have material values; check and central activity add smaller bonuses. The thread returns the top UCI move and removes its lock. The referee checks the move, applies it, writes the updated FEN and creates the opponent’s lock. The rules are on the CPU; candidate scoring is on the GPU. The same device can be assigned to both threads when only one GPU is available.”

## Slide 3 — Demonstration and visualization (1:40–2:35)

“Here is a sample match. After every move, the board is drawn as an 8-by-8 text grid with coordinates, and the output names the SAN and UCI move, which backend scored it, the number of legal choices, and the selected device. At game end the program reports checkmate, draw, or the move limit, plus the final FEN. Run `python play.py --backend auto --pause 0.4` to watch at presentation speed. For two GPUs, pass `--white-device 0 --black-device 1 --backend cuda`.”

## Slide 4 — Limits and takeaway (2:35–3:00)

“This is an intentionally small GPU workload: chess normally has only dozens of legal moves, so kernel launch overhead can exceed the computation. The point is to demonstrate two GPU-backed competitors, device assignment, candidate-parallel work, process isolation, and a clear turn handoff. This move ranker is not a search engine; it shows a complete legal game, but stronger strategy would add GPU-parallel lookahead.”

## Recording checklist

- Run `python play.py --backend auto --pause 0.4` and capture the console.
- Show the CUDA kernel and trace one move from FEN to returned UCI.
- Mention that the current workstation has one detected GPU; use device 0 for both here. Two-device assignment is supported when a second CUDA device is available.
- Keep the video around three minutes and export as MP4.
