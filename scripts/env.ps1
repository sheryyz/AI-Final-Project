# Dot-source in PowerShell. All paths are scoped to this checkout and process.
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:TEMP = Join-Path $ProjectRoot '.cache/tmp'
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $ProjectRoot '.cache/pip'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:UV_CACHE_DIR = Join-Path $ProjectRoot '.cache/uv'
$env:TORCH_HOME = Join-Path $ProjectRoot '.cache/torch'
$env:OPENVINO_TELEMETRY_DISABLED = '1'
$env:DO_NOT_TRACK = '1'
$env:NEO_CACHE_DIR = Join-Path $ProjectRoot '.cache/neo'
New-Item -ItemType Directory -Force -Path $env:NEO_CACHE_DIR | Out-Null
$env:MPLCONFIGDIR = Join-Path $ProjectRoot '.cache/matplotlib'
$env:XDG_CACHE_HOME = Join-Path $ProjectRoot '.cache'
$env:PYTHONPATH = Join-Path $ProjectRoot 'src'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
if (Test-Path "$ProjectRoot/.venv/Scripts/python.exe") {
    $env:VIRTUAL_ENV = "$ProjectRoot/.venv"
    $env:PATH = "$ProjectRoot/.venv/Scripts;$env:PATH"
}
