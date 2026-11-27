param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [int]$Runs = 3,
    [int]$NPredict = 256,
    [string]$Url = 'http://127.0.0.1:8080',
    [string]$PromptFile = 'C:\Users\mshat\Desktop\cascade\bench\prompts\code01.txt'
)
# Wait for llama-server, run N greedy completions, store timings JSON by tag.
$ok = $false
foreach ($i in 1..80) {
    try { if ((Invoke-RestMethod "$Url/health" -TimeoutSec 2).status -eq 'ok') { $ok = $true; break } } catch {}
    Start-Sleep 3
}
if (-not $ok) { Write-Output "HEALTH TIMEOUT for $Tag"; exit 1 }
$prompt = [System.IO.File]::ReadAllText($PromptFile)
$out = @()
foreach ($run in 1..$Runs) {
    $body = @{ prompt = $prompt; n_predict = $NPredict; temperature = 0; seed = 1 } | ConvertTo-Json
    $r = Invoke-RestMethod -Uri "$Url/completion" -Method Post -Body ([System.Text.Encoding]::UTF8.GetBytes($body)) -ContentType 'application/json; charset=utf-8' -TimeoutSec 600
    $t = $r.timings
    $rec = [ordered]@{ tag = $Tag; run = $run; tps = $t.predicted_per_second }
    foreach ($k in 'draft_n', 'draft_n_accepted', 'predicted_n', 'predicted_ms') {
        if ($null -ne $t.$k) { $rec[$k] = $t.$k }
    }
    $out += [pscustomobject]$rec
    $draft = ''
    if ($null -ne $t.draft_n) { $draft = " draft $($t.draft_n_accepted)/$($t.draft_n)" }
    Write-Output ("{0} run {1}: {2:N2} t/s{3}" -f $Tag, $run, $t.predicted_per_second, $draft)
}
$out | ConvertTo-Json | Set-Content "C:\Users\mshat\Desktop\cascade\bench\results\api_$Tag.json" -Encoding utf8
