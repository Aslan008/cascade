param([string]$Url = 'http://127.0.0.1:8080/completion')
# B5 sweep: per-request speculative n_max, 3 runs each, greedy (temp 0).
$prompt = [System.IO.File]::ReadAllText('C:\Users\mshat\Desktop\cascade\bench\prompts\code01.txt')
$out = @()
foreach ($nmax in 4, 6, 8, 12) {
    foreach ($run in 1, 2, 3) {
        $body = @{
            prompt      = $prompt
            n_predict   = 256
            temperature = 0
            seed        = 1
            speculative = @{ n_max = $nmax; n_min = 1 }
        } | ConvertTo-Json -Depth 4
        $r = Invoke-RestMethod -Uri $Url -Method Post -Body ([System.Text.Encoding]::UTF8.GetBytes($body)) -ContentType 'application/json; charset=utf-8' -TimeoutSec 300
        $t = $r.timings
        $out += [pscustomobject][ordered]@{
            n_max        = $nmax
            run          = $run
            tps          = $t.predicted_per_second
            draft_n      = $t.draft_n
            draft_acc    = $t.draft_n_accepted
            predicted_n  = $t.predicted_n
            predicted_ms = $t.predicted_ms
        }
        Write-Output ("n_max={0} run={1}: {2:N2} t/s, draft accepted {3}/{4}" -f $nmax, $run, $t.predicted_per_second, $t.draft_n_accepted, $t.draft_n)
    }
}
$out | ConvertTo-Json | Set-Content 'C:\Users\mshat\Desktop\cascade\bench\results\b5_sweep.json' -Encoding utf8
Write-Output "sweep done -> b5_sweep.json"
