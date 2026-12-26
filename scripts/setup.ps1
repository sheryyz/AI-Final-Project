# Windows x64, PowerShell 5.1+. Downloads and installs inside this checkout.
[CmdletBinding()]
param([string]$IndexUrl = "https://pypi.org/simple", [switch]$Offline, [switch]$IntelGpu,
      [switch]$Video)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/env.ps1"
$python = Join-Path $ProjectRoot '.tools/py312/tools/python.exe'
$venv = Join-Path $ProjectRoot '.venv'
$exe = Join-Path $venv 'Scripts/python.exe'
if (!(Test-Path -LiteralPath $exe)) {
    if (!(Test-Path -LiteralPath $python)) {
        $zip = Join-Path $ProjectRoot '.tools/python.zip'
        New-Item -ItemType Directory -Force -Path "$ProjectRoot/.tools" | Out-Null
        if (!(Test-Path -LiteralPath $zip)) {
            if ($Offline) { throw 'Missing .tools/python.zip for offline setup.' }
            $url = 'https://api.nuget.org/v3-flatcontainer/python/3.12.10/python.3.12.10.nupkg'
            curl.exe -fsSL --retry 5 --retry-all-errors -o "$zip.part" $url
            if ($LASTEXITCODE) { throw 'Download failed' }
            Move-Item -LiteralPath "$zip.part" -Destination $zip
        }
        $sha = '0EB85C2DFCCCCF1B17352DE4C397F69194035B7D37149EACC16F1147D93DE3B8'
        if ((Get-FileHash -LiteralPath $zip).Hash -ne $sha) { throw 'Python archive checksum mismatch' }
        Expand-Archive -LiteralPath $zip -DestinationPath "$ProjectRoot/.tools/py312"
    }
    & $python -m venv $venv
    if ($LASTEXITCODE) { throw 'venv creation failed' }
}
$wheels = Join-Path $ProjectRoot '.cache/wheels'
New-Item -ItemType Directory -Force -Path $wheels | Out-Null
$flags = @('--index-url', $IndexUrl)
if ($Offline) { $flags = @('--no-index') }
if ($IntelGpu) { $flags += @('-r', "$ProjectRoot/requirements-intel.txt") }
if ($Video) { $flags += @('-r', "$ProjectRoot/requirements-video.txt") }
& $exe -m pip install --only-binary=:all: --find-links $wheels @flags -r "$ProjectRoot/requirements.txt"
if ($LASTEXITCODE) { throw 'Dependency installation failed' }
& $exe -m pip check
if ($LASTEXITCODE) { throw 'Dependency check failed' }
