# Windows PowerShell. Run from this checkout with .\run.ps1 -Mode all
param([ValidateSet('tracking','demo','all','full','replay','test','video','tune','reconnect','support')][string]$Mode='tracking',
      [ValidateSet('CPU','GPU')][string]$Device='CPU',
      [ValidateSet('0002','0006','0007','0008','0010','0013','0014','0016','0018')]
      [string[]]$Sequences=@('0002','0014'),
      [int]$Jobs=6, [switch]$Direct, [switch]$Curl, [switch]$ReuseDetections)
$ErrorActionPreference='Stop'
. "$PSScriptRoot/scripts/env.ps1"
if (!(Test-Path -LiteralPath "$ProjectRoot/.venv/Scripts/python.exe")) {
    throw 'Run scripts/setup.ps1 before running the project.'
}
function Invoke-ProjectPython {
    & "$ProjectRoot/.venv/Scripts/python.exe" -u @args
    if ($LASTEXITCODE) { throw "Python command failed: $args" }
}
Push-Location $ProjectRoot
try {
    if ($Mode -eq 'test') {
        Invoke-ProjectPython -m unittest discover -s tests -v
        return
    }
    if ($Mode -eq 'video') {
        Invoke-ProjectPython -m vehicle.comparison
        Invoke-ProjectPython scripts/verify_comparison.py
        return
    }
    Invoke-ProjectPython scripts/fetch_tracking.py
    if ($Mode -eq 'tune') {
        Invoke-ProjectPython -m vehicle.snapshot restore-dev
        Invoke-ProjectPython -m vehicle.reconnect_experiment tune --jobs 2
        return
    }
    if ($Mode -eq 'reconnect') {
        Invoke-ProjectPython -m vehicle.snapshot restore
        Invoke-ProjectPython -m vehicle.reconnect_experiment validate --jobs 2
        Invoke-ProjectPython -m vehicle.reconnect_audit
        Invoke-ProjectPython -m vehicle.reconnect_plot
        return
    }
    if ($Mode -eq 'support') {
        Invoke-ProjectPython -m vehicle.snapshot restore-dev
        Invoke-ProjectPython -m vehicle.snapshot restore
        Invoke-ProjectPython -m vehicle.gap_support
        return
    }
    if ($Mode -in @('full','replay')) {
        if ($Mode -eq 'full') {
            $options = @('--sequences','val','--jobs',"$Jobs")
            if ($Direct) { $options += '--direct' }
            if ($Curl) { $options += '--curl' }
            Invoke-ProjectPython scripts/fetch_images.py @options
            $options = @('--backend',$Device)
            if ($ReuseDetections) { $options += '--reuse' }
            Invoke-ProjectPython -m vehicle.full_detection @options
        } else {
            Invoke-ProjectPython -m vehicle.snapshot restore
        }
        foreach ($source in 'permatrack','yolox','tiled') {
            Invoke-ProjectPython -m vehicle.experiment --source $source
            Invoke-ProjectPython -m vehicle.events --run "${source}_val"
        }
        Invoke-ProjectPython -m vehicle.strata_detection
        Invoke-ProjectPython -m vehicle.strata_tracking
        Invoke-ProjectPython -m vehicle.validation_plots
        Invoke-ProjectPython -m vehicle.explorer
        Invoke-ProjectPython scripts/verify_outputs.py --full
        return
    }
    if ($Mode -in @('tracking','all')) {
        Invoke-ProjectPython -m vehicle.experiment
        Invoke-ProjectPython -m vehicle.events
    }
    if ($Mode -in @('demo','all')) {
        $options = @('--sequences') + $Sequences + @('--jobs',"$Jobs")
        if ($Direct) { $options += '--direct' }
        if ($Curl) { $options += '--curl' }
        Invoke-ProjectPython scripts/fetch_images.py @options
        foreach ($seq in $Sequences) {
            foreach ($source in 'yolox','tiled') {
                $tag = "${source}_val_$seq"
                $view = if ($source -eq 'tiled') { ' tiles' } else { '' }
                $suffix = if ($source -eq 'tiled') { '_tiled' } else { '' }
                $cache = if ($source -eq 'tiled') { "tiled/$seq.npz" } else { "$seq.npz" }
                if (!$ReuseDetections -or !(Test-Path "data/detections/$cache")) {
                    $params = @('--seq',$seq,'--threads','4')
                    if ($source -eq 'tiled') { $params += '--tiled' }
                    Invoke-ProjectPython -m vehicle.detector @params
                }
                Invoke-ProjectPython -m vehicle.experiment --source $source --seq $seq
                Invoke-ProjectPython -m vehicle.events --run $tag
                $tracks = "outputs/runs/$tag/both/data/$seq.txt"
                $out = "outputs/demo/$seq$suffix.mp4"
                Invoke-ProjectPython -m vehicle.render --seq $seq --tracks $tracks --output $out --label "YOLOX-S$view + C-TWiX   /   Gate + Adaptive"
            }
            Invoke-ProjectPython -m vehicle.detection_eval --seq $seq
        }
    }
    Invoke-ProjectPython -m vehicle.figures
} finally {
    Pop-Location
}
