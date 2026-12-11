param(
    [Parameter(Mandatory = $true)]
    [string]$UtkImageRoot,

    [Parameter(Mandatory = $true)]
    [string]$AgeDbImageRoot,

    [Parameter(Mandatory = $true)]
    [string]$ImageNetWeightsPath,

    [int[]]$Seeds = @(43, 44),

    [string]$OutputRoot = "artifacts\seed_comparison"
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$baselineScript = Join-Path $PSScriptRoot "train_mobilenet_age.py"
$coralScript = Join-Path $PSScriptRoot "train_coral_age.py"
$utkManifest = Join-Path $projectRoot "work\utkface\manifest.csv"
$ageDbManifest = Join-Path $projectRoot "work\agedb\manifest.csv"
$outputRoot = if ([System.IO.Path]::IsPathRooted($OutputRoot)) {
    [System.IO.Path]::GetFullPath($OutputRoot)
} else {
    [System.IO.Path]::GetFullPath((Join-Path $projectRoot $OutputRoot))
}

foreach ($requiredPath in @($python, $baselineScript, $coralScript, $utkManifest, $ageDbManifest, $UtkImageRoot, $AgeDbImageRoot, $ImageNetWeightsPath)) {
    if (-not (Test-Path -LiteralPath $requiredPath)) {
        throw "Required file or directory not found: $requiredPath"
    }
}

function Invoke-AgeRun {
    param(
        [string]$ModelName,
        [string]$ScriptPath,
        [int]$Seed
    )

    $runDirectory = Join-Path $outputRoot "${ModelName}_seed_${Seed}"
    $metadataPath = Join-Path $runDirectory "run_metadata.json"
    if (Test-Path -LiteralPath $runDirectory) {
        if (Test-Path -LiteralPath $metadataPath) {
            $saved = Get-Content -LiteralPath $metadataPath -Raw | ConvertFrom-Json
            $savedSeed = if ($saved.configuration) { $saved.configuration.seed } else { $saved.config.seed }
            if ([int]$savedSeed -eq $Seed) {
                Write-Host "Skipping completed $ModelName run for seed $Seed."
                return
            }
            throw "Output directory contains a different completed run: $runDirectory. Choose a new -OutputRoot."
        }
        Write-Host "Restarting incomplete $ModelName run for seed $Seed."
    }

    Write-Host "Starting $ModelName with seed $Seed..."
    $arguments = @(
        $ScriptPath,
        "--utk-image-root", $UtkImageRoot,
        "--utk-manifest", $utkManifest,
        "--agedb-image-root", $AgeDbImageRoot,
        "--agedb-manifest", $ageDbManifest,
        "--imagenet-weights-path", $ImageNetWeightsPath,
        "--image-size", "128",
        "--batch-size", "64",
        "--head-epochs", "3",
        "--finetune-epochs", "5",
        "--patience", "2",
        "--seed", "$Seed",
        "--output-dir", $runDirectory
    )
    & $python @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$ModelName run failed for seed $Seed (exit code $LASTEXITCODE)."
    }
}

New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null
foreach ($seed in $Seeds) {
    Invoke-AgeRun -ModelName "scalar" -ScriptPath $baselineScript -Seed $seed
    Invoke-AgeRun -ModelName "coral" -ScriptPath $coralScript -Seed $seed
}

$summaryRows = foreach ($seed in $Seeds) {
    $scalarPath = Join-Path $outputRoot "scalar_seed_$seed\run_metadata.json"
    $coralPath = Join-Path $outputRoot "coral_seed_$seed\run_metadata.json"
    if (-not (Test-Path -LiteralPath $scalarPath) -or -not (Test-Path -LiteralPath $coralPath)) {
        throw "Cannot summarize seed $seed because one or both completed metadata files are missing."
    }
    $scalar = Get-Content -LiteralPath $scalarPath -Raw | ConvertFrom-Json
    $coral = Get-Content -LiteralPath $coralPath -Raw | ConvertFrom-Json
    $scalarMetrics = $scalar.validation_metrics
    $coralMedian = $coral.validation_metrics.median_age_metrics
    $coralExpected = $coral.validation_metrics.expected_age_metrics
    [pscustomobject]@{
        Seed = $seed
        ScalarMAE = $scalarMetrics.mae
        ScalarSubjectMacroMAE = $scalarMetrics.subject_macro_mae
        ScalarAgeGroupMacroF1 = $scalarMetrics.age_group.macro_f1
        CoralMedianMAE = $coralMedian.mae
        CoralMedianSubjectMacroMAE = $coralMedian.subject_macro_mae
        CoralExpectedMAE = $coralExpected.mae
        CoralAgeGroupMacroF1 = $coralMedian.age_group.macro_f1
        Coral90PctRawCoverage = $coral.validation_metrics.ordinal_distribution.raw_90pct_interval_coverage
        Coral90PctRawMeanWidthYears = $coral.validation_metrics.ordinal_distribution.raw_90pct_interval_mean_width_years
        PairedMAEDifferenceCoralMedianMinusScalar = $coralMedian.mae - $scalarMetrics.mae
    }
}

$summaryCsv = Join-Path $outputRoot "paired_seed_summary.csv"
$summaryJson = Join-Path $outputRoot "paired_seed_summary.json"
$summaryRows | Export-Csv -LiteralPath $summaryCsv -NoTypeInformation -Encoding utf8
$summaryRows | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $summaryJson -Encoding utf8
Write-Host "Completed seed runs. Summary: $summaryCsv"
