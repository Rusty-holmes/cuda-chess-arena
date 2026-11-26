$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path build | Out-Null
if ($env:OS -eq 'Windows_NT') { nvcc -O2 -shared -Xcompiler /MD cuda/chess_eval.cu -o build/chess_eval.dll }
else { nvcc -O2 -shared -Xcompiler -fPIC cuda/chess_eval.cu -o build/libchess_eval.so }
