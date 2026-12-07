param(
    [string]$UnityEditor = 'C:\Program Files\Unity 6000.2.9f1\Editor\Unity.exe',
    [string]$OutputDirectory,
    [string]$LogDirectory,
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
$project = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../UnityNormalHmdAgentDemo'))
if (-not (Test-Path -LiteralPath $UnityEditor -PathType Leaf)) { throw 'Unity Editor not found. Pass -UnityEditor for your local Unity 6000.2.9f1 installation.' }
$stamp = [DateTime]::UtcNow.ToString('yyyyMMdd_HHmmss_fff')
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $PSScriptRoot ('Build/' + $stamp) }
if (-not $LogDirectory) { $LogDirectory = Join-Path $PSScriptRoot ('Logs/' + $stamp) }
$OutputDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)
$LogDirectory = [System.IO.Path]::GetFullPath($LogDirectory)
if (Test-Path -LiteralPath $LogDirectory) { throw 'Choose a new log directory; prior evidence will not be overwritten.' }
New-Item -ItemType Directory -Path $LogDirectory | Out-Null
$env:HVMF_BUILD_OUTPUT = $OutputDirectory
$env:HVMF_BUILD_STATUS = Join-Path $LogDirectory 'build_status.json'
$method = if ($PrepareOnly) { 'HvmfDemo1Editor.HvmfDemoBuilder.PrepareData' } else { 'HvmfDemo1Editor.HvmfDemoBuilder.BuildWindows' }
$arguments = @('-batchmode','-nographics','-quit','-projectPath',('"'+$project+'"'),'-executeMethod',$method,'-logFile',('"'+(Join-Path $LogDirectory 'editor.log')+'"'))
$editorProcess = Start-Process -FilePath $UnityEditor -ArgumentList $arguments -WindowStyle Hidden -PassThru -Wait
if ($editorProcess.ExitCode -ne 0) { throw ('Unity exited with code ' + $editorProcess.ExitCode + '; inspect editor.log.') }
if (-not $PrepareOnly) {
    if (-not (Test-Path -LiteralPath $env:HVMF_BUILD_STATUS)) { throw 'Unity returned without the build receipt.' }
    $result = Get-Content -LiteralPath $env:HVMF_BUILD_STATUS -Raw | ConvertFrom-Json
    if ($result.status -ne 'PASS') { throw 'Unity build did not pass.' }
    Write-Output ('Built: ' + (Join-Path $OutputDirectory 'HVMF_Collaborative_Demo.exe'))
}
