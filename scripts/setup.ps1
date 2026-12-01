$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
$memoPreviousGroup = $env:UV_NO_GROUP
$memoPreviousHfHome = $env:HF_HOME
$memoPreviousHfXet = $env:HF_HUB_DISABLE_XET
$memoPreviousImplicitToken = $env:HF_HUB_DISABLE_IMPLICIT_TOKEN
Push-Location -LiteralPath $workspace
try {
    $runStamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
    $setupLogs = New-Item -ItemType Directory -Path (Join-Path 'runs/setup' $runStamp) -Force
    Remove-Item Env:UV_NO_GROUP -ErrorAction SilentlyContinue
    cmd.exe /d /c ('uv sync --locked --no-dev --cache-dir .cache/uv > "{0}\uv-sync.log" 2>&1' -f $setupLogs.FullName)
    if ($LASTEXITCODE -ne 0) { throw "uv sync failed. See $($setupLogs.FullName)\uv-sync.log." }

    $env:HF_HOME = Join-Path $workspace '.cache/hf'
    $env:HF_HUB_DISABLE_XET = '1'
    $env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
    cmd.exe /d /c ('.venv\Scripts\python.exe -m memo_study.download > "{0}\model-download.log" 2>&1' -f $setupLogs.FullName)
    if ($LASTEXITCODE -ne 0) { throw "Model download failed. See $($setupLogs.FullName)\model-download.log." }
    Write-Output "Environment ready. Setup logs are in $($setupLogs.FullName)."
} finally {
    $env:UV_NO_GROUP = $memoPreviousGroup
    $env:HF_HOME = $memoPreviousHfHome
    $env:HF_HUB_DISABLE_XET = $memoPreviousHfXet
    $env:HF_HUB_DISABLE_IMPLICIT_TOKEN = $memoPreviousImplicitToken
    Pop-Location
}
