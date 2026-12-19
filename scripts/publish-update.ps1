# Run from the repo root with PowerShell 7 after reviewing a successful tag build.
# Pass the SHA-256 values printed by the trusted publish job, not user-supplied URLs.
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-fA-F0-9]{64}$')][string]$MacSha256,
    [Parameter(Mandatory)][ValidatePattern('^[a-fA-F0-9]{64}$')][string]$WindowsSha256,
    [string]$Key = (Join-Path $env:LOCALAPPDATA 'LoadedLLM-ReleaseKeys/updater.key'),
    [switch]$Publish
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$config = Get-Content src-tauri/tauri.conf.json -Raw | ConvertFrom-Json
$version = $config.version
if ($version -notmatch '^\d+\.\d+\.\d+$') { throw 'Expected a numeric version.' }
if ($config.plugins.updater.pubkey -cne (Get-Content "$Key.pub" -Raw).Trim()) { throw 'Wrong signing key.' }
if ((git remote get-url origin) -ne 'https://github.com/LoadedLLMdev/LoadedLLM.git') { throw 'Unexpected origin.' }
if ((git config user.email) -ne 'dev@loadedllm.invalid' -or (git config user.name) -ne 'LoadedLLM Team') { throw 'Check repo identity before publishing.' }
$assets = @{
    'darwin-aarch64' = @('LoadedLLM.app.tar.gz', $MacSha256)
    'windows-x86_64' = @('LoadedLLM-Windows-x64-setup.exe', $WindowsSha256)
}
$work = Join-Path '.verification' ("feed-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
$promptedPassword = $false
if ([string]::IsNullOrEmpty($env:TAURI_SIGNING_PRIVATE_KEY_PASSWORD)) {
    $securePass = Read-Host -Prompt 'Enter updater signing key passphrase' -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($securePass)
    try {
        $plainPass = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    } finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }
    if ([string]::IsNullOrEmpty($plainPass)) {
        throw 'Refusing to sign with an empty passphrase. Encrypt your updater signing key with a strong passphrase.'
    }
    $env:TAURI_SIGNING_PRIVATE_KEY_PASSWORD = $plainPass
    $plainPass = $null
    $promptedPassword = $true
}
$feed = [ordered]@{version=$version; platforms=@{}}
try {
    foreach ($platform in $assets.Keys) {
        $file, $expected = $assets[$platform]
        $path = Join-Path $work $file
        $url = "https://github.com/LoadedLLMdev/LoadedLLM/releases/download/v$version/$file"
        Invoke-WebRequest -Uri $url -OutFile $path
        if ((Get-FileHash $path -Algorithm SHA256).Hash -ne $expected) { throw "Unexpected digest for $file" }
        node node_modules/@tauri-apps/cli/tauri.js signer sign -f $Key --app-version $version $path | Out-Null
        if ($LASTEXITCODE) { throw "Signing failed for $file" }
        $sig = (Get-Content "$path.sig" -Raw).Trim()
        $comment = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($sig))
        if ($comment -notmatch "(?m)(?:^|\s)version:$([regex]::Escape($version))(?:\s|$)") { throw 'Missing signed app version.' }
        $feed.platforms[$platform] = @{signature=$sig; url=$url}
    }
} finally {
    if ($promptedPassword) {
        Remove-Item Env:TAURI_SIGNING_PRIVATE_KEY_PASSWORD -ErrorAction SilentlyContinue
    }
}
$manifest = Join-Path $work 'latest.json'
$feed | ConvertTo-Json -Depth 6 | Set-Content $manifest -Encoding utf8NoBOM
Write-Output "Signed manifest: $manifest"
if (!$Publish) { return }
$ref = 'refs/heads/updates'
$existing = git ls-remote --refs origin $ref
if ($LASTEXITCODE) { throw 'Cannot check existing feed.' }
$parent = @()
if ($existing) {
    git fetch --no-tags origin $ref
    $old = git rev-parse FETCH_HEAD
    $previous = (git show "${old}:latest.json" | Out-String | ConvertFrom-Json).version
    if ([version]$previous -ge [version]$version) { throw 'Increment the app version before publishing.' }
    $parent = @('-p', $old)
}
$blob = git hash-object -w $manifest
# PowerShell pipes CRLF on Windows. Use NUL framing so CR cannot enter the filename.
$tree = node -e 'process.stdout.write(require("node:child_process").execFileSync("git",["mktree","-z"],{input:"100644 blob "+process.argv[1]+"\tlatest.json\0"}))' $blob
if ($LASTEXITCODE -or (git ls-tree --name-only $tree) -cne 'latest.json') { throw 'Unexpected feed filename.' }
$commit = git commit-tree $tree @parent -m "Signed updates for LoadedLLM $version"
if ($LASTEXITCODE -or !$commit) { throw 'Cannot create the update feed.' }
git push origin "${commit}:$ref"
if ($LASTEXITCODE) { throw 'Cannot publish the update feed.' }
