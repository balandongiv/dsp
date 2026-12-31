# Run one Codex worker and wait for it. When the login in use reaches its limit, run the same handoff on the next login.
#   pwsh -File run_codex.ps1 <agent> <handoff.md> <instant|medium|high> -Model <luna|terra|sol> [-NetworkAccess]
#        [-AllowLogin <name> -Authorization "<the lecturer's words>"]
# Logins: $HOME/.claude/routing/codex_accounts.json; the one with the most room by its real limits (skill codex-account-monitor).
# -AllowLogin: a login marked "ask" there, only when the lecturer said so for this work.
# -AccountsFile: a fixed list instead, {"last": "", "accounts": [{"name", "home"}]}; the login that worked last goes first.
param(
    [Parameter(Mandatory)] [string] $Agent,
    [Parameter(Mandatory)] [string] $Handoff,
    [Parameter(Mandatory)] [string] $Effort,
    [Parameter(Mandatory)] [string] $Model,
    [switch] $NetworkAccess,
    [string[]] $AllowLogin = @(),
    [string] $Authorization,
    [string] $AccountsFile,  # another list of logins for this run, e.g. one the lecturer allowed for a single part
    [string] $Board = (Join-Path (git rev-parse --show-toplevel) 'agent_board')
)
$ErrorActionPreference = 'Stop'
$file = if ($AccountsFile) { $AccountsFile } else { Join-Path $Board 'codex_accounts.json' }
$config = Get-Content $file -Raw | ConvertFrom-Json
$usage = Join-Path $HOME '.claude/skills/codex-account-monitor/scripts/codex_usage.py'
$byLimits = -not $AccountsFile -and (Test-Path $usage) -and (Test-Path (Join-Path $HOME '.claude/routing/codex_accounts.json'))
$accounts = @($config.accounts | Where-Object name -eq $config.last) + @($config.accounts | Where-Object name -ne $config.last)
$log, $exitFile = "$Board/logs/$Agent.log", "$Board/logs/$Agent.exit.json"
$options = @{ Model = $Model }
if ($NetworkAccess) { $options.NetworkAccess = $true }

# Until the worker has finished, this file tells a later session what to start again.
$pending = "$Board/pending/$Agent.json"
New-Item -ItemType Directory -Force (Split-Path $pending) | Out-Null
function Save-Pending([string] $Why) {
    $network = if ($NetworkAccess) { ' -NetworkAccess' } else { '' }
    if ($AllowLogin) { $network += " -AllowLogin $($AllowLogin -join ',') -Authorization `"$($Authorization -replace '"', "'")`"" }
    if ($AccountsFile) { $network += " -AccountsFile $AccountsFile" }
    @{ agent = $Agent; handoff = $Handoff; reason = $Why; time = (Get-Date).ToString('s')
       again = "pwsh -File .claude/skills/lecture-storyboard/scripts/run_codex.ps1 $Agent $Handoff $Effort -Model $Model$network" } |
        ConvertTo-Json | Set-Content $pending -Encoding utf8
}
Save-Pending 'running, or this session was closed while it ran'

if ($AllowLogin -and -not $Authorization) { throw '-AllowLogin needs -Authorization "<the lecturer''s words>".' }
# A newer board launcher picks, switches and waits by itself: then start it once and wait for the end.
$launcherPicks = $byLimits -and (Select-String -Path "$Board/launch_codex.ps1" -Pattern 'Select-CodexLogin' -Quiet)
if ($launcherPicks) {
    if ($AllowLogin) { $options.AllowLogin = $AllowLogin; $options.Authorization = $Authorization }
    Remove-Item $exitFile -ErrorAction SilentlyContinue
    & "$Board/launch_codex.ps1" $Agent $Handoff $Effort @options
    while (-not (Test-Path $exitFile)) { Start-Sleep -Seconds 5 }
    $rc = (Get-Content $exitFile -Raw | ConvertFrom-Json).rc
    if ($rc -eq 0) { Remove-Item $pending } else { Save-Pending "stopped with rc=$rc; read the log first" }
    Get-Content $log -Tail 25
    exit $rc
}
$failed = @()
while ($true) {
    if ($byLimits) {
        $pickArgs = @($usage, 'pick', '--pid', $PID)
        foreach ($n in ($AllowLogin -split ',' | Where-Object { $_ })) { $pickArgs += @('--allow', $n) }
        foreach ($n in $failed) { $pickArgs += @('--skip', $n) }
        $line = [string](python @pickArgs | Select-Object -Last 1)
        if ($LASTEXITCODE -ne 0) { Write-Output $line; break }
        $account = [pscustomobject]@{ name = ($line -split '\|')[0]; home = ($line -split '\|')[1] }
    } else {
        $account = $accounts | Where-Object name -notin $failed | Select-Object -First 1
        if (-not $account) { break }
    }
    $failed += $account.name  # not again in this run
    if (-not (Test-Path "$($account.home)/auth.json")) { Write-Output "$($account.name): not logged in, skipped"; continue }
    Remove-Item $exitFile -ErrorAction SilentlyContinue
    $env:CODEX_HOME = $account.home
    $env:ORCA_CODEX_HOME = $null
    Write-Output "$Agent starts on login '$($account.name)'"
    & "$Board/launch_codex.ps1" $Agent $Handoff $Effort @options
    while (-not (Test-Path $exitFile)) { Start-Sleep -Seconds 5 }
    $rc = (Get-Content $exitFile -Raw | ConvertFrom-Json).rc
    # Only Codex's own error lines count: a handoff may quote the same words.
    $limit = Select-String -Path $log -Pattern '^ERROR.*(usage limit|out of credits|quota|rate limit)' -Quiet
    if ($rc -eq 0 -or -not $limit) {
        if (-not $byLimits) {
            $config.last = $account.name
            $config | ConvertTo-Json -Depth 4 | Set-Content $file -Encoding utf8
        }
        if ($rc -eq 0) { Remove-Item $pending } else { Save-Pending "stopped with rc=$rc, no credit limit; read the log first" }
        Write-Output "$Agent finished on login '$($account.name)', rc=$rc"
        Get-Content $log -Tail 25
        exit $rc
    }
    Copy-Item $log "$log.$($account.name).txt" -Force
    Write-Output "Login '$($account.name)' reached its limit"
}
Save-Pending 'all logins reached their limit'
Write-Output 'No login has credit left. Ask the lecturer.'
exit 75
