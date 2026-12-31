# Run one Codex worker and wait for it. When the login in use reaches its limit, run the same handoff on the next login.
#   pwsh -File run_codex.ps1 <agent> <handoff.md> <instant|medium|high> -Model <luna|terra|sol> [-NetworkAccess]
# Logins: agent_board/codex_accounts.json {"last": "", "accounts": [{"name", "home"}]}. The login that worked last goes first.
param(
    [Parameter(Mandatory)] [string] $Agent,
    [Parameter(Mandatory)] [string] $Handoff,
    [Parameter(Mandatory)] [string] $Effort,
    [Parameter(Mandatory)] [string] $Model,
    [switch] $NetworkAccess,
    [string] $AccountsFile,  # another list of logins for this run, e.g. one the lecturer allowed for a single part
    [string] $Board = (Join-Path (git rev-parse --show-toplevel) 'agent_board')
)
$ErrorActionPreference = 'Stop'
$file = if ($AccountsFile) { $AccountsFile } else { Join-Path $Board 'codex_accounts.json' }
$config = Get-Content $file -Raw | ConvertFrom-Json
$accounts = @($config.accounts | Where-Object name -eq $config.last) + @($config.accounts | Where-Object name -ne $config.last)
$log, $exitFile = "$Board/logs/$Agent.log", "$Board/logs/$Agent.exit.json"
$options = @{ Model = $Model }
if ($NetworkAccess) { $options.NetworkAccess = $true }

# Until the worker has finished, this file tells a later session what to start again.
$pending = "$Board/pending/$Agent.json"
New-Item -ItemType Directory -Force (Split-Path $pending) | Out-Null
function Save-Pending([string] $Why) {
    $network = if ($NetworkAccess) { ' -NetworkAccess' } else { '' }
    if ($AccountsFile) { $network += " -AccountsFile $AccountsFile" }
    @{ agent = $Agent; handoff = $Handoff; reason = $Why; time = (Get-Date).ToString('s')
       again = "pwsh -File .claude/skills/lecture-storyboard/scripts/run_codex.ps1 $Agent $Handoff $Effort -Model $Model$network" } |
        ConvertTo-Json | Set-Content $pending -Encoding utf8
}
Save-Pending 'running, or this session was closed while it ran'

foreach ($account in $accounts) {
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
        $config.last = $account.name
        $config | ConvertTo-Json -Depth 4 | Set-Content $file -Encoding utf8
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
