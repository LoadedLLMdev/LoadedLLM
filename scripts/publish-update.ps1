# Run from the repo root with PowerShell 7 after reviewing a successful tag build.
# Pass the SHA-256 values printed by the trusted publish job, not user-supplied URLs.
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-fA-F0-9]{64}$')][string]$SourceSha256,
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
$file = "LoadedLLM-v$version-source.zip"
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
    $path = Join-Path $work $file
    $url = "https://github.com/LoadedLLMdev/LoadedLLM/releases/download/v$version/$file"
    Invoke-WebRequest -Uri $url -OutFile $path
    if ((Get-FileHash $path -Algorithm SHA256).Hash -ne $SourceSha256) { throw "Unexpected digest for $file" }
    node node_modules/@tauri-apps/cli/tauri.js signer sign -f $Key --app-version $version $path | Out-Null
    $sig = (Get-Content "$path.sig" -Raw).Trim()
    $comment = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($sig))
    if ($comment -notmatch "(?m)^trusted comment:(?:.*\s)version:$([regex]::Escape($version))(?:\s|$)") { throw 'Missing signed app version.' }
    foreach ($platform in @('darwin-aarch64','windows-x86_64','linux-x86_64')) {
        $feed.platforms[$platform] = @{signature=$sig; url=$url}
    }
} finally {
    if ($promptedPassword) {
        Remove-Item Env:TAURI_SIGNING_PRIVATE_KEY_PASSWORD -ErrorAction SilentlyContinue
    }
}
$manifest = Join-Path $work 'source.json'
$feed | ConvertTo-Json -Depth 6 | Set-Content $manifest -Encoding utf8NoBOM
Write-Output "Signed manifest: $manifest"
if (!$Publish) { return }
# Preserve the legacy latest.json unchanged for pre-migration clients.
$ref = 'refs/heads/updates'
git fetch --no-tags origin $ref
$old = git rev-parse FETCH_HEAD
foreach ($name in @('latest.json','source.json')) {
    if (git ls-tree --name-only $old -- $name) {
        $previous = (git show "${old}:$name" | Out-String | ConvertFrom-Json).version
        if ([version]$previous -ge [version]$version) { throw 'Increment the app version before publishing.' }
    }
}
$blob = git hash-object -w $manifest
$priorIndex = $env:GIT_INDEX_FILE
try {
    $env:GIT_INDEX_FILE = Join-Path (Resolve-Path $work) 'index'
    git read-tree $old
    git update-index --add --cacheinfo "100644,$blob,source.json"
    $tree = git write-tree
} finally {
    $env:GIT_INDEX_FILE = $priorIndex
}
$commit = git commit-tree $tree -p $old -m "Signed source update for LoadedLLM $version"
git push origin "${commit}:$ref"
