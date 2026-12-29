# Never treat an unavailable engine, remediation or an ambiguous exit code as a pass.
$ErrorActionPreference = 'Stop'
function Write-Report([string]$Line) {
    Write-Host $Line
    Add-Content -LiteralPath $env:GITHUB_STEP_SUMMARY -Value "$Line  " -Encoding UTF8
}

$targets = [ordered]@{
    ZIP = $env:LOADEDLLM_TEST_ZIP
    EXE = "$env:SOURCE\src-tauri\target\release\loadedllm.exe"
}
$hashes = @{}
foreach ($label in $targets.Keys) {
    try {
        $hashes[$label] = (Get-FileHash -LiteralPath $targets[$label] -Algorithm SHA256).Hash
        Write-Report "$label SHA-256 $($hashes[$label])"
    } catch { Write-Report "$label hash unavailable - $($_.Exception.Message)" }
}

$ready = $false
$updated = $false
try {
    $status = Get-MpComputerStatus
    Write-Report "Defender $($status.AMProductVersion), engine $($status.AMEngineVersion), intelligence $($status.AntivirusSignatureVersion), antivirus enabled $($status.AntivirusEnabled)"
    if (!$status.AMServiceEnabled -or !$status.AntivirusEnabled) { throw 'Defender is inactive' }
    $mp = "$env:ProgramData\Microsoft\Windows Defender\Platform\$($status.AMProductVersion)-0\MpCmdRun.exe"
    if (!(Test-Path -LiteralPath $mp)) { $mp = "$env:ProgramFiles\Windows Defender\MpCmdRun.exe" }
    if ((Get-AuthenticodeSignature -FilePath $mp).Status -ne 'Valid') { throw 'Cannot verify Defender executable' }
    $ready = $true
    & $mp -SignatureUpdate
    $code = $LASTEXITCODE
    $status = Get-MpComputerStatus
    Write-Report "Update exit $code, platform $($status.AMProductVersion), engine $($status.AMEngineVersion), intelligence $($status.AntivirusSignatureVersion) dated $($status.AntivirusSignatureLastUpdated)"
    $updated = $code -eq 0 -and $status.AntivirusSignatureVersion -and !$status.DefenderSignaturesOutOfDate
} catch { Write-Report "Defender availability or update failed - $($_.Exception.Message)" }

# GitHub's disposable Windows image can exclude both drives and skip archives.
# Only strengthen protection on the hosted VM. Never change a developer machine.
$archives = $false
if ($ready -and $env:GITHUB_ACTIONS -eq 'true' -and $env:VERIFY_RUNNER -eq 'github-hosted') {
    try {
        $prefs = Get-MpPreference
        foreach ($root in $prefs.ExclusionPath) {
            if ($root -in @('C:\', 'C:')) {
                Remove-MpPreference -ExclusionPath $root
                Write-Report 'Removed inherited system drive exclusion for the hosted VM'
            }
        }
        if ($prefs.DisableArchiveScanning) {
            Set-MpPreference -DisableArchiveScanning $false
        }
        Start-Sleep -Seconds 5
        $archives = (Get-MpPreference).DisableArchiveScanning -eq $false
        Write-Report "Archive scanning enabled - $archives"
    } catch { Write-Report "Could not confirm hosted scan policy - $($_.Exception.Message)" }
}

$passed = 0
foreach ($label in $targets.Keys) {
    $path = $targets[$label]
    try {
        if (!$ready) { throw 'Defender unavailable' }
        if (!$hashes[$label]) { throw 'No readable input' }
        # Hosted runner work directories can be skipped even with exit code zero.
        # Scan identical bytes in a new profile directory on the disposable VM.
        $folder = New-Item -ItemType Directory -Path (Join-Path $env:USERPROFILE ("LoadedLLM-review-" + [guid]::NewGuid()))
        $path = (Copy-Item -LiteralPath $path -Destination $folder.FullName -PassThru).FullName
        if ((Get-FileHash -LiteralPath $path).Hash -ne $hashes[$label]) { throw 'Scan copy mismatch' }
        $output = & $mp -Scan -ScanType 3 -File $path
        $code = $LASTEXITCODE
        $output | ForEach-Object { Write-Host $_ }
        Write-Report "$label scan exit $code"
        if ($output -match 'Bearfoos|Threat\s*:|found [1-9]') {
            Write-Report "$label DETECTION - review Defender output"
            continue
        }
        if ($output -match 'was skipped') { throw 'Defender skipped the scan' }
        if ($code -ne 0 -or !($output -match 'found no threats')) { throw 'No explicit clean result' }
        if ((Get-FileHash -LiteralPath $path).Hash -ne $hashes[$label]) { throw 'Target changed' }
        if ($label -eq 'ZIP' -and !$archives) { throw 'Archive scanning unconfirmed' }
        if (!$updated) { throw 'Scan reported no threats but current definitions were not confirmed' }
        Write-Report "$label verified - no threats found"
        $passed++
    } catch { Write-Report "$label UNVERIFIED - $($_.Exception.Message)" }
}
if ($passed -ne $targets.Count) {
    try {
        Get-MpThreat | Select-Object ThreatName, IsActive, DidThreatExecute | Format-Table
    } catch { Write-Host 'Threat history unavailable' }
    throw 'Windows security verification incomplete or detection reported. Review the job summary.'
}
