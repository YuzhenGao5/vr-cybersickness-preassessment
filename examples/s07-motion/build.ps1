# Build the saved scene in a new project folder. No changes to the museum.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Stage,
    [string]$Unity=(Join-Path $env:ProgramFiles 'Unity 6000.2.9f1\Editor\Unity.exe')
)
$ErrorActionPreference='Stop'
$src=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\UnityCanopyCourt')).Path
$Stage=[IO.Path]::GetFullPath($Stage)
$repo=(Split-Path -Parent $src) + [IO.Path]::DirectorySeparatorChar
if ((Test-Path -LiteralPath $Stage) -or $Stage.StartsWith($repo,[StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a new staging folder outside this checkout.'
}
if (!(Test-Path -LiteralPath $Unity -PathType Leaf)) { throw "Missing editor $Unity" }
$proj=Join-Path $Stage 'Project'
$player=Join-Path $Stage 'Player'
$log=Join-Path $Stage 'build.log'
$dirs=@('Assets','Packages','ProjectSettings')
function Read-ProjectDigests([string]$Root) {
    $out=[ordered]@{}
    foreach ($name in $dirs) {
        Get-ChildItem -LiteralPath (Join-Path $Root $name) -Recurse -File -Force | Sort-Object FullName |
            ForEach-Object {
                $key=$_.FullName.Substring($Root.Length+1).Replace('\','/')
                $out[$key]=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
            }
    }
    return $out
}
$source=Read-ProjectDigests $src
New-Item -Path $proj -ItemType Directory | Out-Null
$source | ConvertTo-Json | Set-Content (Join-Path $Stage 'source.json') -Encoding utf8
foreach ($name in $dirs) { Copy-Item -LiteralPath (Join-Path $src $name) -Destination $proj -Recurse -Force }
if (($source | ConvertTo-Json) -cne ((Read-ProjectDigests $proj) | ConvertTo-Json)) { throw 'Copy mismatch' }
$peer=Join-Path $PSScriptRoot 'bridge\CanopyModelPeer.cs'
Copy-Item -LiteralPath $peer -Destination (Join-Path $proj 'Assets\Canopy\Runtime')
$prev=$env:CANOPY_WINDOWS
try {
    $env:CANOPY_WINDOWS=$player
    $opts=@('-batchmode','-quit','-force-d3d11','-projectPath',('"{0}"' -f $proj),
            '-logFile',('"{0}"' -f $log),'-executeMethod','Canopy.Editor.CourtBuilder.BuildWindows')
    $proc=Start-Process -FilePath $Unity -ArgumentList $opts -WindowStyle Hidden -PassThru
    $proc.WaitForExit()
    $code=$proc.ExitCode
} finally { $env:CANOPY_WINDOWS=$prev }
$lines=Select-String -Path $log -Pattern 'CANOPY |error CS[0-9]|Exception:|BuildFailed' | ForEach-Object Line
$lines
if ($code -ne 0 -or !($lines -match 'CANOPY build Succeeded')) { throw "Unity failed code $code. See $log" }
if (($source | ConvertTo-Json) -cne ((Read-ProjectDigests $src) | ConvertTo-Json)) {throw 'Source changed'}
$scene='Assets/Canopy/CanopyCourt.unity'
if ((Get-FileHash -LiteralPath (Join-Path $proj $scene)).Hash -ne $source[$scene]) { throw 'Scene mismatch' }
$sealed=[ordered]@{ editor=$Unity; flags=$opts; code=$code; summary=$lines; scene_sha256=$source[$scene]
    original_unchanged=$true; files=$source.Count; peer_sha256=(Get-FileHash -LiteralPath $peer).Hash.ToLowerInvariant()
    player=[ordered]@{}
}
Get-ChildItem -LiteralPath $player -Recurse -File -Force | Sort-Object FullName | ForEach-Object {
    $key=$_.FullName.Substring($player.Length+1).Replace('\','/')
    $sealed.player[$key]=(Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant()
}
$sealed | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $Stage 'build.json') -Encoding utf8
Write-Host "Temporary player is in $player"
