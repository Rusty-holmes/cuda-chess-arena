$ErrorActionPreference = 'Stop'
$cudaRoot = $env:CUDA_PATH
if (-not $cudaRoot) { $cudaRoot = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5' }
$nvcc = Join-Path $cudaRoot 'bin\nvcc.exe'
if (-not (Test-Path -LiteralPath $nvcc)) { throw "nvcc not found at $nvcc" }
$vswhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
$vsPath = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) { throw 'Visual C++ x64 build tools are required.' }
$devCmd = Join-Path $vsPath 'Common7\Tools\VsDevCmd.bat'
$source = Join-Path $PSScriptRoot 'cuda\chess_eval.cu'
$buildDir = Join-Path $PSScriptRoot 'build'
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null
$output = Join-Path $buildDir 'chess_eval.dll'
$command = 'call "' + $devCmd + '" -arch=x64 -no_logo && "' + $nvcc + '" -O2 -shared -Xcompiler=/MD -arch=sm_75 "' + $source + '" -o "' + $output + '"'
& $env:ComSpec /d /s /c $command
if ($LASTEXITCODE -ne 0) { throw "CUDA build failed with exit code $LASTEXITCODE" }
Write-Output "Built $output"
