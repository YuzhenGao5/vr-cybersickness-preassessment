[CmdletBinding()]
param(
    [string] $Editor = (Join-Path $env:ProgramFiles 'Unity 6000.2.9f1\Editor\Unity.exe'),
    [string] $Player = '',
    [switch] $Rebuild,
    [switch] $Regenerate
)
# Test a fresh copy, never load or save the operator's current editor scene.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath $Editor -PathType Leaf)) { throw "Missing local Unity editor: $Editor" }
if (-not $Player) { $Player = Join-Path $root 'Builds\Windows\CanopyCourt.exe' }
$work = Join-Path ([System.IO.Path]::GetTempPath()) ("CanopyCheck-"+[guid]::NewGuid().ToString('N').Substring(0,10))
New-Item -ItemType Directory -Path $work | Out-Null
Write-Output "Isolated outputs: $work"
foreach ($name in @('Assets','Packages','ProjectSettings','Tools')) {
    Copy-Item -LiteralPath (Join-Path $root $name) -Destination $work -Recurse
}

function Invoke-CanopyProcess([string] $Exe, [string[]] $Argv, [string] $Tag) {
    $log = Join-Path $work ($Tag+'.log')
    $argvAll = @('-batchmode','-force-d3d11','-logFile',('"{0}"' -f $log)) + $Argv
    $proc = Start-Process -FilePath $Exe -ArgumentList $argvAll -WindowStyle Hidden -WorkingDirectory $work -PassThru
    $proc.WaitForExit()
    if (Test-Path -LiteralPath $log) {
        Select-String -LiteralPath $log -SimpleMatch 'CANOPY ' | ForEach-Object { $_.Line }
    }
    if ($proc.ExitCode -ne 0) { throw "$Tag exited with $($proc.ExitCode). Inspect $log" }
}
function Invoke-CanopyEditor([string] $Method) {
    $opts = @('-quit','-projectPath',('"{0}"' -f $work),'-executeMethod',("Canopy.Editor.CourtBuilder."+$Method))
    if ($Method -eq 'Assemble') { $opts += '-recreateCanopy' }
    Invoke-CanopyProcess $Editor $opts $Method
}
if ($Regenerate) { Invoke-CanopyEditor 'Assemble' }
Invoke-CanopyEditor 'Verify'
if ($Regenerate -or $Rebuild -or -not (Test-Path -LiteralPath $Player -PathType Leaf)) {
    $prior = $env:CANOPY_WINDOWS
    try {
        $env:CANOPY_WINDOWS = Join-Path $work 'Builds\Windows'
        Invoke-CanopyEditor 'BuildWindows'
        $Player = Join-Path $env:CANOPY_WINDOWS 'CanopyCourt.exe'
    } finally { $env:CANOPY_WINDOWS = $prior }
}
$playerPath = (Resolve-Path -LiteralPath $Player).Path
$proof = Join-Path $work 'PlayerProof'
Invoke-CanopyProcess $playerPath @('-screen-fullscreen','0','-courtStart','5','-courtProbe',('"{0}"' -f $proof)) 'Player'
for ($i=1; $i -le 11; $i++) {
    $name='S{0:D2}.png' -f $i
    $ref = (Get-FileHash -LiteralPath (Join-Path $work "Checks\Views\$name")).Hash
    $got = (Get-FileHash -LiteralPath (Join-Path $proof $name)).Hash
    if ($ref -ne $got) { throw "PNG mismatch $name. Inspect both images before attributing the cause." }
}
Write-Output "11 matching camera PNGs on this machine."
if (Get-Command python -ErrorAction SilentlyContinue) {
    python (Join-Path $work 'Tools\evidence.py') $proof (Split-Path -Parent $playerPath)
    if ($LASTEXITCODE -ne 0) { throw 'Player evidence check failed.' }
    python (Join-Path $work 'Tools\floor.py')
    if ($LASTEXITCODE -ne 0) { throw 'Floor check failed.' }
} else {
    Write-Output 'Python not found. Skipped optional floor and CSV rechecks.'
}
Write-Output "Results: $work\Checks"
