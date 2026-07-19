$ErrorActionPreference = "Stop"

while ($null -ne ($line = [Console]::In.ReadLine())) {
  if ([string]::IsNullOrWhiteSpace($line)) {
    continue
  }
  $request = $line | ConvertFrom-Json
  if ($request.method -eq "slow") {
    Start-Sleep -Milliseconds 15000
  }
  if ($request.method -eq "exit") {
    exit 9
  }
  if ($request.method -eq "bad_id") {
    $response = @{ id = "wrong-id"; ok = $true; result = @{ status = "ok" } }
  } elseif ($request.method -eq "error") {
    $response = @{
      id = $request.id
      ok = $false
      error = @{
        code = "fake_error"
        message = "fake failure"
        details = @{ retryable = $false }
      }
    }
  } else {
    $response = @{ id = $request.id; ok = $true; result = @{ status = "ok" } }
  }
  [Console]::Out.WriteLine(($response | ConvertTo-Json -Compress -Depth 8))
  [Console]::Out.Flush()
}
