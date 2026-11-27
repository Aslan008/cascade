param(
    [Parameter(Mandatory = $true)][int]$NMax,
    [string]$Url = 'http://127.0.0.1:8080'
)
# Wait for server, then 3 greedy completion runs; append timings to JSON.
$ok = $false
foreach ($i in 1..80) {
    try { if ((Invoke-RestMethod "$Url/health" -TimeoutSec 2).status -eq 'ok') { $ok = $true; break } } catch {}
    Start-Sleep 3
}
if (-not $ok) { Write-Output "HEALTH TIMEOUT for n_max=$NMax"; exit 1 }
$prompt = [System.IO.File]::ReadAllText('C:\Users\mshat\Desktop\cascade\bench\prompts\code01.txt')
$out = @()
foreach ($run in 1, 2, 3) {
    $body = @{ prompt = $prompt; n_predict = 256; temperature = 0; seed = 1 } | ConvertTo-Json
    $r = Invoke-RestMethod -Uri "$Url/completion" -Method Post -Body ([System.Text.Encoding]::UTF8.GetBytes($body)) -ContentType 'application/json; charset=utf-8' -TimeoutSec 300
    $t = $r.timings
    $out += [pscustomobject][ordered]@{
        n_max = $NMax; run = $run
        tps = $t.predicted_per_second
        draft_n = $t.draft_n; draft_acc = $t.draft_n_accepted
        predicted_n = $t.predicted_n; predicted_ms = $t.predicted_ms
    }
    Write-Output ("n_max={0} run={1}: {2:N2} t/s, accepted {3}/{4}" -f $NMax, $run, $t.predicted_per_second, $t.draft_n_accepted, $t.draft_n)
}
$out | ConvertTo-Json | Set-Content "C:\Users\mshat\Desktop\cascade\bench\results\b5_nmax$NMax.json" -Encoding utf8
