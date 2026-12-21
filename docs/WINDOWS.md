# Reproduce the ARC studies on native Windows

[PowerShell driver](../scripts/infer.ps1) · [ARC study](ARC.md) · [One-model protocol](ARC-CHAIN.md) · [Weight identities](IDENTITY.md)

Run the commands below from the repository root in PowerShell 7 (`pwsh.exe`) with local script execution permitted. The driver combines [arc.sh](../arc.sh) and [arc_chain.sh](../arc_chain.sh). It defaults to offline CPU replay. Only `-Infer` requests new model evaluations. The [five-model SCALE screen](#reproduce-the-five-model-scale-screen) has separate replay and inference commands below.

## Start with the archived evidence

Use 64-bit CPython 3.12 and NumPy 2.2.6 to match the study. If those are already installed, set `$python` to that interpreter and skip environment setup.

~~~powershell
py -3.12 -m venv .arc-cpu
$python = '.\.arc-cpu\Scripts\python.exe'
& $python -m pip install 'numpy==2.2.6'
~~~

Preview the commands, then reproduce the reports in a new directory. A preview creates no output, so both invocations can use the same destination.

~~~powershell
.\scripts\infer.ps1 -Python $python -Out .\rerun\windows-check -DryRun
.\scripts\infer.ps1 -Python $python -Out .\rerun\windows-check
~~~

The preview verifies the protocol manifests, recorded tensor identities and discarded-answer archive. It checks Python imports, path separation and the command order. It skips model loading, trial archives, device checks and inference. Add `-Infer -Retime -DryRun` to inspect the GPU schedule from the CPU environment. `-Smoke` is an alias for `-DryRun`.

CPU replay validates the archived censuses, recomputes the seven neighboring comparisons and checks the final-step benchmark. It reconstructs all 32 one-model replays and checks the nine measured transcripts against the archived predictions. The new `arc` and `arc-chain` reports must match the published files byte for byte, including tables derived from saved timings. This reanalyzes recorded measurements. It cannot measure how fast your machine runs inference.

## Run a new GPU experiment

Full inference needs a compatible NVIDIA GPU and driver. Use the [pinned Windows environment](../requirements-harness-win.txt). The following setup uses `uv` and retrieves the CUDA wheel separately.

~~~powershell
uv venv --python 3.12 .harness
$python = '.\.harness\Scripts\python.exe'
uv pip install --python $python --no-deps --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128'
uv pip install --python $python -r requirements-harness-win.txt
~~~

The first full run downloads both pinned formats for eight checkpoints and the two ARC test shards. It creates a checked FP16 copy of each original. Allow at least **140 GB** for the model files alone. Choose a cache and output directory that do not yet exist and are separate from each other.

~~~powershell
$cache = '.\cache'
.\scripts\infer.ps1 -Python $python -Cache $cache -Out .\rerun\windows-live -Infer -Retime -DryRun
.\scripts\infer.ps1 -Python $python -Cache $cache -Out .\rerun\windows-live -Infer -Retime
~~~

To use an already verified cache without changing it or downloading anything, select a different output directory and pass `-Staged`.

~~~powershell
.\scripts\infer.ps1 -Python $python -Cache $cache -Out .\rerun\windows-repeat -Infer -Staged -Retime
~~~

| Option | Effect |
|---|---|
| `-Python` | Path to one interpreter executable. Defaults to `python.exe` on the search path. |
| `-Cache` | Input directory. Defaults to `SLICE_CACHE` if set, otherwise `cache` in the repository. CPU replay uses no weights. |
| `-Out` | A new directory. Defaults to `SLICE_OUT` if set, otherwise `rerun` in the repository. |
| `-Infer` | Stage weights if needed, score all eight censuses and run all nine live chain trials. |
| `-Retime` | With `-Infer`, also run the separate warm-reference benchmark at 143k. The one-model trials always run during inference. |
| `-Staged` | With `-Infer`, read already converted models and test shards from the cache. Implies offline mode. |
| `-Offline` | With `-Infer` alone, require both raw model formats and all test inputs locally. Create a new `verified` tree in that dedicated cache. Refuse to replace one that exists. |
| `-DryRun` | Check inputs and print the plan without running it. For `-Staged` and `-Offline`, also check required local filenames. Full file hashes are verified at use. |

Explicit relative paths are resolved from the calling directory. The driver sets the repository root on `PYTHONPATH` for child processes, limits CPU math libraries to one thread, sets the same deterministic CUDA workspace and tokenizer controls as the study, then restores the previous environment and directory. The Hugging Face libraries stay offline. In a new non-offline cache the project's downloader fetches pinned URLs directly.

The raw offline layout follows [artifacts.json](artifacts.json) and [weights.json](weights.json). It includes `step<step>\` with the export and tokenizer files, `upstream\step<step>\pytorch_model.bin` with the original and the two `ARC-*\test-00000-of-00001.parquet` files. A staged cache needs only the test shards and `verified\step<step>\` with the converted model, configuration and tokenizer files. Never point `-Out` at archived results or at the cache. The driver refuses existing output directories, including empty ones. Interrupted runs retain their partial files. Use a fresh destination for the replacement run.

## What a successful run establishes

Before the chain timings, every regenerated non-latency census array must match the archive exactly. The report checks the deterministic summaries and trial tables. Each arm then gets a separate Python process and starts with no saved scores. The six checkpoints in the timing study run from 138k to 143k.

| Replay | First | Second | Third |
|---:|---|---|---|
| 0 | census | fresh | shared |
| 1 | fresh | shared | census |
| 2 | shared | census | fresh |

New timings reflect the local machine. The driver checks the actual submitted IDs, choices, decisions and charges, including unused reference answers, and compares `arc-chain\work.csv` to the archive. It leaves new measurements in `arc\timing.csv` when requested and `arc-chain\timings.csv` for the one-model experiment. Hardware, software and floating-point differences can change predictions or margins. A mismatch stops the run so the affected records remain available for diagnosis. Keep the original evidence unchanged.

## Reproduce the five-model SCALE screen

The [replacement study](SCALE.md) compares five smaller Pythia exports with the archived, fully scored 2.8B reference. It has its own commands. The ARC driver above does not run SCALE. Each example creates a new directory under `rerun` so earlier results and interrupted attempts remain available.

### Common PowerShell setup

Use a fresh PowerShell 7 session at the repository root. Run this block before either path. Select the interpreter in the next block. The environment controls apply only to this session.

~~~powershell
$ErrorActionPreference = 'Stop'
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONHASHSEED = '0'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:BLIS_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:TQDM_DISABLE = $env:HF_HUB_OFFLINE = $env:HF_DATASETS_OFFLINE = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

function Invoke-ScalePython {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Python exited with $LASTEXITCODE" }
}

function Confirm-ScaleScreen([string]$Evidence, [string]$Out) {
    $csv = Join-Path $Out 'screens.csv'
    if (Test-Path -LiteralPath $csv) { throw "Refusing to replace $csv" }
    $arc = Join-Path $Evidence 'arc'
    $logs = Join-Path $Evidence 'scale'
    Invoke-ScalePython .\scripts\scale.py replay $arc $logs $csv
    Invoke-ScalePython -S .\verify_scale.py $Evidence --exact
    Invoke-ScalePython -S .\scripts\scale_pairing.py $Evidence
    $expected = Get-FileHash -Algorithm SHA256 -LiteralPath .\results\scale\screens.csv
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $csv).Hash -ne $expected.Hash) {
        throw "Screen differs from the archive. Inspect $csv"
    }
    Write-Host "Matched all 320 screen rows in $csv"
}

foreach ($name in 'CHECKPOINTS', 'WEIGHTS', 'CORRECTED', 'SCALE', 'SCALE-CACHE') {
    $lines = @(Get-Content -LiteralPath ".\docs\$name.sha256")
    if (-not $lines.Count) { throw "Empty protocol manifest $name" }
    foreach ($line in $lines) {
        $hash, $file = $line -split '\s+', 2
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash -ne $hash) {
            throw "Protocol hash mismatch in $file"
        }
    }
}
~~~

### Replay on CPU with NumPy

Use the CPU interpreter from the start of this guide. This path needs neither downloads nor a GPU. It reconstructs 45 timed request sequences and 320 sampled decisions from saved answers. The standard-library check independently reconstructs the schedules and stopping rules. The pairing report identifies identical requests, pilot splits, extra questions and recorded time differences.

~~~powershell
$python = '.\.arc-cpu\Scripts\python.exe'
& {
    $out = (New-Item -ItemType Directory -Path ".\rerun\scale-cpu-$(New-Guid)\scale").FullName
    Confirm-ScaleScreen .\results $out
}
~~~

For just the independent checks, run `& $python -S .\verify_scale.py --exact` and `& $python -S .\scripts\scale_pairing.py`. Neither writes a CSV.

### Measure the five candidates on CUDA

Use the pinned `.harness` setup above. SCALE needs the two ARC test shards and [five compact exports](scale.json). The downloads total about 12.3 GB. The reference predictions are already in the repository. You can skip staging the eight large checkpoint models. The strict verifier expects the same GPU name and Torch, Transformers and lm-eval versions as [the archived incumbent](../results/arc/step143000.json). Check those conditions before downloading.

~~~powershell
$python = '.\.harness\Scripts\python.exe'
$cache = '.\cache\windows-scale'
& {
    Invoke-ScalePython -S -c "from verify_scale import ROOT, calibration; calibration(ROOT / 'arc')"
    $ref = Get-Content -Raw -LiteralPath .\results\arc\step143000.json | ConvertFrom-Json
    $actual = Invoke-ScalePython -c 'import torch, transformers, lm_eval; print(torch.cuda.get_device_name(), torch.__version__, transformers.__version__, lm_eval.__version__, sep=chr(10))'
    $expected = @($ref.device, $ref.torch, $ref.transformers, $ref.lm_eval)
    if (($actual -join '|') -cne ($expected -join '|')) {
        throw 'The current device or inference packages differ from the archived incumbent.'
    }
}
~~~

For the first staging run, use a new cache. These two downloaders fetch pinned URLs directly. Skip this block if the cache is already populated.

~~~powershell
& {
    New-Item -ItemType Directory -Path $cache | Out-Null
    Invoke-ScalePython .\scripts\artifacts.py $cache ARC-Challenge/test ARC-Easy/test
    Invoke-ScalePython .\scripts\scale_weights.py $cache
}
~~~

The following run uses only local files. It checks the downloaded bytes, copies all archived ARC census records for the independent verifier and starts one process per candidate. The 1.4B export uses two shards. Each process checks every loaded FP16 parameter against the FP32 export, scores a separate census and runs three rotations of census, uniform and routed trials.

~~~powershell
& {
    Invoke-ScalePython .\scripts\artifacts.py $cache ARC-Challenge/test ARC-Easy/test --offline
    Invoke-ScalePython .\scripts\scale_weights.py $cache --offline
    $root = (New-Item -ItemType Directory -Path ".\rerun\scale-live-$(New-Guid)").FullName
    $out = (New-Item -ItemType Directory -Path (Join-Path $root 'scale')).FullName
    $arc = Join-Path $root 'arc'
    Copy-Item -LiteralPath .\results\arc -Destination $arc -Recurse
    Write-Host "Saving SCALE measurements in $root"
    foreach ($size in '70m', '160m', '410m', '1b', '1.4b') {
        $log = Join-Path $out "$size.log"
        & $python -u .\scripts\scale.py live $cache $arc $out $size 2>&1 | Tee-Object -FilePath $log
        if ($LASTEXITCODE -ne 0) {
            Add-Content -LiteralPath $log -Value "Process exited with $LASTEXITCODE"
            throw "Stopped at $size. Keep the failure record in $log"
        }
    }
    Confirm-ScaleScreen $root $out
    Invoke-ScalePython -S .\scripts\scale_compare.py .\results $root
}
~~~

Each completed process writes a compressed JSON record under the new `scale` directory. Keep the logs if the process exits before writing that record. Rerun the measurement block with a fresh destination after correcting the cause. The CSV comparison checks decisions and charges. A [second check](SCALE-CACHE.md) compares every recorded prediction and the submitted batches with the archive. It allows different timings and raw likelihoods. Timings vary by run, and every trial pays for its own answers even when another method requests the same IDs.
