param([string]$Python = "python", [switch]$CpuOnly)
$ErrorActionPreference = "Stop"
$taskStage = $PSScriptRoot
$taskProject = Split-Path -Parent $taskStage
$taskVenv = Join-Path $taskProject '.venv'
$taskPython = Join-Path $taskVenv 'Scripts\python.exe'
$taskUpstream = Join-Path $taskStage 'upstream\MixVPR'
$taskCommit = '4043915cef24818003ece1a8112bc8a24e69abe0'

if (-not (Test-Path -LiteralPath $taskPython)) {
    & $Python -m venv $taskVenv
    if ($LASTEXITCODE -ne 0) { throw 'Python venv creation failed. Pass -Python with a Python 3.12 executable.' }
}
if (-not (Test-Path -LiteralPath (Join-Path $taskUpstream '.git'))) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $taskUpstream) | Out-Null
    git clone https://github.com/amaralibey/MixVPR.git $taskUpstream
    if ($LASTEXITCODE -ne 0) { throw 'Official source download failed' }
    git -C $taskUpstream checkout --detach $taskCommit
    if ($LASTEXITCODE -ne 0) { throw 'Could not select pinned official source revision' }
}
$taskActualCommit = git -C $taskUpstream rev-parse HEAD
if ($taskActualCommit -ne $taskCommit) { throw 'Existing upstream revision differs; preserve it and inspect before replacing anything.' }
$taskIndex = if ($CpuOnly) { 'https://download.pytorch.org/whl/cpu' } else { 'https://download.pytorch.org/whl/cu124' }
& $taskPython -m pip install torch==2.6.0 torchvision==0.21.0 --index-url $taskIndex
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }
& $taskPython -m pip install -r (Join-Path $taskStage 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
& $taskPython (Join-Path $taskStage 'doctor.py')
if ($LASTEXITCODE -ne 0) { throw 'Environment check failed' }
Write-Output 'Environment ready. Run download_assets.py, then evaluate.py.'
