<#
.SYNOPSIS
Replay both ARC studies on Windows. Only -Infer launches scoring.
.DESCRIPTION
See docs/WINDOWS.md. Use -DryRun to validate the plan without creating files,
downloading inputs, importing PyTorch or running a trial.
#>
[CmdletBinding()]
param(
    [string]$Python = 'python.exe',
    [string]$Cache = $env:SLICE_CACHE,
    [string]$Out = $env:SLICE_OUT,
    [switch]$Infer,
    [switch]$Staged,
    [switch]$Offline,
    [switch]$Retime,
    [Alias('Smoke')][switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (($Staged -or $Retime) -and -not $Infer) {
    throw '-Staged and -Retime require -Infer. The default is CPU replay.'
}
$repo = (Get-Item -LiteralPath (Join-Path $PSScriptRoot '..')).FullName
if (-not $Cache) { $Cache = Join-Path $repo 'cache' }
if (-not $Out) { $Out = Join-Path $repo 'rerun' }
# Resolve arguments relative to the caller before switching to the package root.
$Cache = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Cache)
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
if (Test-Path -LiteralPath $Python -PathType Leaf) {
    $exe = (Get-Item -LiteralPath $Python).FullName
} else {
    $exe = (Get-Command -Name $Python -CommandType Application | Select-Object -First 1).Source
}

function Invoke-ArcPython {
    param([Parameter(Mandatory)][string[]]$Arguments)
    Write-Host ('> python -B ' + ($Arguments -join ' '))
    if ($DryRun) { return }
    & $exe -B @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python failed with exit code $LASTEXITCODE running $($Arguments[0])."
    }
}

function Compare-ArcOutput {
    param([string]$RelativePath)
    Write-Host "Check archived bytes for $RelativePath"
    if ($DryRun) { return }
    $expected = Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path 'results' $RelativePath)
    $actual = Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $Out $RelativePath)
    if ($actual.Hash -ne $expected.Hash) { throw "Archive mismatch in $RelativePath" }
}

$environment = @{
    PYTHONPATH = $repo
    PYTHONUTF8 = '1'
    PYTHONDONTWRITEBYTECODE = '1'
    PYTHONHASHSEED = '0'
    OMP_NUM_THREADS = '1'
    OPENBLAS_NUM_THREADS = '1'
    MKL_NUM_THREADS = '1'
    BLIS_NUM_THREADS = '1'
    NUMEXPR_NUM_THREADS = '1'
    TOKENIZERS_PARALLELISM = 'false'
    TQDM_DISABLE = '1'
    HF_HUB_OFFLINE = '1'
    HF_DATASETS_OFFLINE = '1'
    CUBLAS_WORKSPACE_CONFIG = ':4096:8'
}
$prior = @{}
Push-Location -LiteralPath $repo
try {
    foreach ($name in $environment.Keys) {
        $prior[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $environment[$name], 'Process')
    }
    foreach ($manifest in 'CHECKPOINTS', 'WEIGHTS', 'CORRECTED', 'ARC-CHAIN', 'ARC-RESTART') {
        $lines = @(Get-Content -LiteralPath "docs/$manifest.sha256")
        if (-not $lines.Count) { throw "Empty protocol manifest $manifest" }
        foreach ($line in $lines) {
            if ($line -cnotmatch '^([a-f0-9]{64})  (docs/[A-Za-z0-9.-]+)$') {
                throw "Invalid protocol manifest $manifest"
            }
            $expected = $Matches[1]
            $file = $Matches[2]
            if ((Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash -ne $expected) {
                throw "Protocol hash mismatch in $file"
            }
        }
    }
    # The selected interpreter resolves junctions and validates the archive locks.
    # Pass the program literally and supply all paths separately through sys.argv.
    $preflight = @'
import importlib.util
import json
import os
from pathlib import Path
import sys

if sys.version_info < (3, 10):
    raise SystemExit('Python 3.10 or later required')
import numpy as np
from scripts import arc, arc_chain
from scripts.artifacts import STEPS
from verify_weights import verify

def check(condition, message):
    if not condition:
        raise SystemExit(message)

root = Path.cwd().resolve()
cache, out = (Path(x).resolve() for x in sys.argv[1:3])
mode, action = sys.argv[3:5]
check(action in ('preview', 'execute'), 'Invalid preflight action')
archive = (root / 'results').resolve()
for script in (arc, arc_chain):
    check(Path(script.__file__).resolve().parent == root / 'scripts', 'Incorrect PYTHONPATH')
for dest in (cache, out):
    check(dest != root and not dest.is_relative_to(archive), 'Refusing repository or archived path ' + str(dest))
check(not cache.is_relative_to(out) and not out.is_relative_to(cache), 'Cache and Out must be separate trees')
check(not os.path.lexists(sys.argv[2]) and not out.exists(), 'Out already exists. Choose a new directory.')
check(not out.is_relative_to((root / 'cache').resolve()), 'Out cannot be inside the repository cache')
if mode == 'new':
    check(not os.path.lexists(sys.argv[1]) and not cache.exists(), 'Choose a new cache, or use -Staged or -Offline.')
    check((root / 'cache').resolve() not in cache.parents, 'Use a separate input directory')
if mode == 'offline':
    check(not os.path.lexists(cache / 'verified'), 'Refusing to replace verified weights. Use -Staged.')
if mode in ('staged', 'offline'):
    sources = json.loads((root / 'docs/artifacts.json').read_text(encoding='utf8'))
    required = [k for k in sources if k.startswith(('ARC-Challenge/test', 'ARC-Easy/test'))]
    weights = [k for k in sources if k.startswith('step')]
    if mode == 'staged':
        required += ['verified/' + k for k in weights]
    else:
        required += weights + list(json.loads((root / 'docs/weights.json').read_text(encoding='utf8')))
    for name in required:
        check((cache / name).is_file(), 'Missing cached file ' + name)
verify(root)
print('Validated protocol and identity records with Python', sys.version.split()[0], 'and NumPy', np.__version__)
if action == 'execute':
    required = ['arc/summary.json', 'arc/comparisons.csv', 'arc/trials.csv', 'arc-chain/work.csv']
    required += ['arc/step' + str(step) + '.npz' for step in STEPS]
    if mode == 'replay':
        required += ['arc/timing.csv', 'arc/census.csv', 'arc-chain/summary.json', 'arc-chain/timings.csv']
    else:
        for package in ('torch', 'lm_eval', 'transformers', 'psutil', 'pyarrow', 'accelerate', 'safetensors'):
            check(importlib.util.find_spec(package) is not None, 'Missing inference package ' + package)
    for name in required:
        check((archive / name).is_file(), 'Missing archived result ' + name)
    out.mkdir(parents=True, exist_ok=False)
    if mode == 'new':
        cache.mkdir(parents=True, exist_ok=False)
'@
    $mode = 'replay'
    if ($Infer) {
        $mode = 'new'
        if ($Offline) { $mode = 'offline' }
        if ($Staged) { $mode = 'staged' }
    }
    $action = if ($DryRun) { 'preview' } else { 'execute' }
    & $exe -B -c $preflight $Cache $Out $mode $action
    if ($LASTEXITCODE -ne 0) { throw "ARC preflight failed with exit code $LASTEXITCODE." }

    $arcOutput = Join-Path $Out 'arc'
    $chainOutput = Join-Path $Out 'arc-chain'
    $census = Join-Path $repo 'results/arc'
    $runs = Join-Path $repo 'results/arc-chain'
    $reportFlags = @('--timing')
    if ($Infer) {
        $flags = @()
        if ($Offline -or $Staged) { $flags = @('--offline') }
        if (-not $Staged) {
            # weights.py hides CUDA before reading and converting the original tensors.
            Invoke-ArcPython -Arguments (@('-u', 'scripts/weights.py', $Cache) + $flags)
        }
        foreach ($step in '100000', '120000', '138000', '139000', '140000', '141000', '142000', '143000') {
            Invoke-ArcPython -Arguments (@('-u', 'scripts/arc.py', $Cache, $arcOutput, $step) + $flags)
        }
        Invoke-ArcPython -Arguments @('scripts/compare_arrays.py', 'results/arc', $arcOutput)
        $census = $arcOutput
        if ($Retime) {
            Invoke-ArcPython -Arguments @('-u', 'scripts/arc.py', $Cache, $arcOutput, '143000', '--benchmark', '--offline')
        }
    }
    if (-not $Infer -or $Retime) { $reportFlags += '--require-bench' }
    Invoke-ArcPython -Arguments (@('scripts/arc_report.py', $census, $arcOutput) + $reportFlags)
    foreach ($file in 'summary.json', 'trials.csv', 'comparisons.csv') {
        Compare-ArcOutput "arc/$file"
    }
    if (-not $Infer) {
        Compare-ArcOutput 'arc/timing.csv'
        Compare-ArcOutput 'arc/census.csv'
    } else {
        $runs = $chainOutput
        $policies = @('census', 'fresh', 'shared')
        foreach ($rep in 0, 1, 2) {
            foreach ($position in 0, 1, 2) {
                $arm = $policies[($rep + $position) % 3]
                Invoke-ArcPython -Arguments @('-u', 'scripts/arc_chain.py', $Cache, $census, $chainOutput, '--rep', "$rep", '--arm', $arm)
            }
        }
    }
    Invoke-ArcPython -Arguments @('scripts/arc_chain.py', $Cache, $census, $chainOutput, '--runs', $runs)
    Compare-ArcOutput 'arc-chain/work.csv'
    if (-not $Infer) {
        Compare-ArcOutput 'arc-chain/timings.csv'
        Compare-ArcOutput 'arc-chain/summary.json'
    }
    if ($DryRun) {
        Write-Host 'Dry run only. Skipped trial archives, device checks, inference and all output writes.'
    } else {
        Write-Host "Reconciled both ARC studies in $Out"
    }
} finally {
    foreach ($name in $prior.Keys) {
        [Environment]::SetEnvironmentVariable($name, $prior[$name], 'Process')
    }
    Pop-Location
}
