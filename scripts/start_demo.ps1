param(
    [string]$CondaEnv = "PN-RISK",
    [string]$Config = "configs\inference\demo.yml",
    [string]$HostAddress = "127.0.0.1",
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

function Quote-PSLiteral {
    param([string]$Value)
    return "'" + $Value.Replace("'", "''") + "'"
}

function Get-PortOwner {
    param([int]$Port)
    $connection = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -eq $connection) {
        return $null
    }
    $process = Get-CimInstance Win32_Process -Filter "ProcessId = $($connection.OwningProcess)" -ErrorAction SilentlyContinue
    [pscustomobject]@{
        Port = $Port
        ProcessId = $connection.OwningProcess
        Name = $process.Name
        CommandLine = $process.CommandLine
    }
}

function Assert-PortFree {
    param([int]$Port)
    $owner = Get-PortOwner -Port $Port
    if ($null -ne $owner) {
        Write-Host ""
        Write-Host "Port $Port is already in use by process $($owner.ProcessId) $($owner.Name)." -ForegroundColor Yellow
        Write-Host $owner.CommandLine
        throw "Please close the existing process or choose another port."
    }
}

function Wait-Http {
    param(
        [string]$Name,
        [string]$Url,
        [int]$TimeoutSeconds = 90
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3
            if ($response.StatusCode -ge 200 -and $response.StatusCode -lt 500) {
                Write-Host "$Name is ready: $Url" -ForegroundColor Green
                return $true
            }
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    Write-Host "$Name did not become ready within $TimeoutSeconds seconds: $Url" -ForegroundColor Yellow
    return $false
}

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$FrontendDir = Join-Path $Root "frontend"
$ConfigPath = Join-Path $Root $Config

Write-Host "CT nodule risk demo launcher" -ForegroundColor Cyan
Write-Host "Project: $Root"

if (-not (Test-Path $ConfigPath)) {
    throw "Config file not found: $ConfigPath"
}
if (-not (Test-Path $FrontendDir)) {
    throw "Frontend directory not found: $FrontendDir"
}
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    throw "conda is not available in PATH. Please open an Anaconda/Miniconda PowerShell and try again."
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "npm is not available in PATH. Please install Node.js or open a shell where npm is available."
}

Assert-PortFree -Port $BackendPort
Assert-PortFree -Port $FrontendPort

Write-Host "Checking conda environment: $CondaEnv"
conda run -n $CondaEnv python --version | Out-Host
if ($LASTEXITCODE -ne 0) {
    throw "Conda environment check failed: $CondaEnv"
}

if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "frontend/node_modules not found. Running npm install..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    try {
        npm install
        if ($LASTEXITCODE -ne 0) {
            throw "npm install failed."
        }
    } finally {
        Pop-Location
    }
}

$qRoot = Quote-PSLiteral $Root
$qFrontend = Quote-PSLiteral $FrontendDir
$qCondaEnv = Quote-PSLiteral $CondaEnv
$qConfig = Quote-PSLiteral $Config
$qHost = Quote-PSLiteral $HostAddress

$backendCommand = "Set-Location -LiteralPath $qRoot; conda run -n $qCondaEnv python app\main.py --config $qConfig --host $qHost --port $BackendPort"
$frontendCommand = "Set-Location -LiteralPath $qFrontend; npm run dev -- --host $HostAddress --port $FrontendPort"

Write-Host "Starting backend on http://$HostAddress`:$BackendPort ..." -ForegroundColor Cyan
Start-Process -FilePath "powershell.exe" -WindowStyle Normal -ArgumentList @(
    "-NoExit",
    "-NoProfile",
    "-ExecutionPolicy",
    "Bypass",
    "-Command",
    $backendCommand
)

Write-Host "Starting frontend on http://$HostAddress`:$FrontendPort ..." -ForegroundColor Cyan
Start-Process -FilePath "powershell.exe" -WindowStyle Normal -ArgumentList @(
    "-NoExit",
    "-NoProfile",
    "-ExecutionPolicy",
    "Bypass",
    "-Command",
    $frontendCommand
)

$backendReady = Wait-Http -Name "Backend" -Url "http://$HostAddress`:$BackendPort/api/health" -TimeoutSeconds 120
$frontendReady = Wait-Http -Name "Frontend" -Url "http://$HostAddress`:$FrontendPort/" -TimeoutSeconds 60

Write-Host ""
Write-Host "Backend URL:  http://$HostAddress`:$BackendPort/api/health"
Write-Host "Frontend URL: http://$HostAddress`:$FrontendPort/"
Write-Host "Close the two spawned PowerShell windows to stop the demo."

if ($frontendReady -and -not $NoBrowser) {
    Start-Process "http://$HostAddress`:$FrontendPort/"
}

if (-not $backendReady -or -not $frontendReady) {
    exit 1
}
