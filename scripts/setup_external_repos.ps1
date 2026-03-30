param(
    [string]$Root = "."
)

$rootPath = Resolve-Path $Root
$externalPath = Join-Path $rootPath "external"
if (-not (Test-Path $externalPath)) {
    New-Item -ItemType Directory -Path $externalPath | Out-Null
}

$londPath = Join-Path $externalPath "lond-drs"
$simcorePath = Join-Path $externalPath "openssl-simcore"

if (-not (Test-Path $londPath)) {
    git clone https://github.com/ican-szu/lond-drs.git $londPath
} else {
    Write-Host "Skip clone: $londPath already exists"
}

if (-not (Test-Path $simcorePath)) {
    git clone https://github.com/sungnyun/openssl-simcore.git $simcorePath
} else {
    Write-Host "Skip clone: $simcorePath already exists"
}

Write-Host "External repositories are ready under: $externalPath"
