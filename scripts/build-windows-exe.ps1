param(
    [string[]]$Features = @(),
    [string]$CudaPath = "",
    [string]$LibClangPath = ""
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$arguments = @("tauri", "build", "--no-bundle")
$selectedFeatures = @($Features | ForEach-Object { $_.Trim() } | Where-Object { $_ })

if ($selectedFeatures -contains "whisper-cuda") {
    if (-not $CudaPath) {
        $CudaPath = $env:CUDA_PATH
    }
    if (-not $CudaPath) {
        $CudaPath = Get-ChildItem -LiteralPath "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending |
            Select-Object -First 1 -ExpandProperty FullName
    }
    if (-not $CudaPath -or -not (Test-Path -LiteralPath (Join-Path $CudaPath "bin\nvcc.exe"))) {
        throw "whisper-cudaにはCUDA Toolkitが必要です。-CudaPathでCUDAルートを指定してください。"
    }
    $env:CUDA_PATH = $CudaPath
    $env:Path = "$(Join-Path $CudaPath 'bin');$(Join-Path $CudaPath 'lib\x64');$env:Path"

    if (-not $LibClangPath) {
        $LibClangPath = $env:LIBCLANG_PATH
    }
    if (-not $LibClangPath -and (Test-Path -LiteralPath "C:\Program Files\LLVM\bin\libclang.dll")) {
        $LibClangPath = "C:\Program Files\LLVM\bin"
    }
    if (-not $LibClangPath -or -not (Test-Path -LiteralPath (Join-Path $LibClangPath "libclang.dll"))) {
        throw "whisper-cudaにはlibclang.dllが必要です。-LibClangPathでLLVMのbinディレクトリを指定してください。"
    }
    $env:LIBCLANG_PATH = $LibClangPath
}

if ($selectedFeatures.Count -gt 0) {
    $arguments += @("--features", ($selectedFeatures -join ","))
}

$buildExitCode = 1
Push-Location -LiteralPath $repoRoot
try {
    & pnpm @arguments
    $buildExitCode = $LASTEXITCODE
}
catch {
    [Console]::Error.WriteLine("Windows release buildを開始できませんでした: $($_.Exception.Message)")
    exit 1
}
finally {
    Pop-Location
}

if ($buildExitCode -ne 0) {
    [Console]::Error.WriteLine("Windows release buildが終了コード $buildExitCode で失敗しました。")
    exit $buildExitCode
}

$exePath = Join-Path $repoRoot "src-tauri\target\release\lingua-overlay.exe"
if (-not (Test-Path -LiteralPath $exePath -PathType Leaf)) {
    [Console]::Error.WriteLine("ビルドは成功しましたが、実行ファイルが見つかりません: $exePath")
    exit 1
}

$exe = Get-Item -LiteralPath $exePath
Write-Output "EXE: $($exe.FullName)"
Write-Output "Size: $($exe.Length) bytes"
exit 0
