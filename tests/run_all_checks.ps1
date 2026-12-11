# Checks C1-C5 in one command (laptop, CPU).  Run from C:\Users\roop1\Final_Project with .venv active:
#     powershell -ExecutionPolicy Bypass -File tests\run_all_checks.ps1
#
#   C1  sampler log-probs are reproducible: replay of 20 stored completions with the same model (+ adapter) and the
#       same batching, |diff| per token < 1e-3.  Round 0 (base) and round 1 (base + DPO-r1 LoRA).
#   C2  clipped policy-gradient loss solves a 3-armed bandit (tests\test_c2_bandit.py)
#   C3  DPO loss = log 2 at pi_theta = pi_ref, and matches TRL DPOTrainer (tests\test_c3_dpo.py)
#   C4  on-policy data (mu = pi_old = pi_theta): w = 1, ratio = 1, no clipping (tests\test_c4_onpolicy.py)
#   +   pruning attention mask in the trainer matches the sampler's evicted spans (tests\test_prune_mask.py)
#   C5  adapter round trip: greedy agreement and perplexity of GGUF + LoRA (llama.cpp) vs the merged HF model.
#       The brief asks to REPORT these, so C5 prints its numbers and passes if the comparison runs.  The HF side
#       (runs\c5\hf_*.jsonl, *.ppl.json) comes from the GPU (scripts\c5_5090.sh); the GGUF side from c5_laptop.ps1.
#
# GPU-side checks (Bhaskera vs plain-PyTorch equivalence, step-0 check) run on the 5090: scripts/bhaskera_check_5090.sh
$ErrorActionPreference = "Continue"
$exe   = "sampler\build\bin\Release\a1_sampler.exe"
$model = "models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"
$results = [ordered]@{}

function Replay([string]$file, [string]$lora) {
    $a = @("--model", $model, "--prompts", "rollouts\prompts_train.jsonl", "--rescore", $file,
           "--rescore-n", "20", "--rescore-mode", "replay", "--threads", "6")
    if ($lora) { $a += @("--lora", $lora) }
    return (& $exe @a 2>$null | Out-String)
}

# C1 -----------------------------------------------------------------------------------------------------------------
foreach ($c in @(@("C1 round 0 (base)", "rollouts\round0.jsonl", ""),
                 @("C1 round 1 (base + DPO-r1)", "rollouts\round1.jsonl", "runs\dpo_r1\adapter.gguf"))) {
    Write-Host "`n=== $($c[0]) ==="
    $out = Replay $c[1] $c[2]
    $out -split "`n" | Where-Object { $_ -match "replayed|C1" } | ForEach-Object { Write-Host $_.Trim() }
    $results[$c[0]] = if ($out -match "C1 PASS") { "PASS" } else { "FAIL" }
}

# C2, C3, C4, pruning mask ------------------------------------------------------------------------------------------
foreach ($t in @(@("C2 bandit", "tests\test_c2_bandit.py"), @("C3 DPO", "tests\test_c3_dpo.py"),
                 @("C4 on-policy", "tests\test_c4_onpolicy.py"), @("pruning mask", "tests\test_prune_mask.py"))) {
    Write-Host "`n=== $($t[0]) ==="
    python $t[1]
    $results[$t[0]] = if ($LASTEXITCODE -eq 0) { "PASS" } else { "FAIL" }
}

# C5 -----------------------------------------------------------------------------------------------------------------
foreach ($r in @("dpo_r1", "b2_r1")) {
    Write-Host "`n=== C5 $r ==="
    $need = @("runs\c5\gguf_$r.jsonl", "runs\c5\hf_$r.jsonl", "runs\c5\hf_$r.ppl.json", "runs\$r\adapter.gguf")
    $missing = $need | Where-Object { -not (Test-Path $_) }
    if ($missing) { Write-Host "missing: $($missing -join ', ')"; $results["C5 $r"] = "FAIL (missing files)"; continue }
    $out = Replay "rollouts\round0.jsonl" "runs\$r\adapter.gguf"
    $ppl = if ($out -match "perplexity[^:]*:\s*([0-9.]+)") { $Matches[1] } else { $null }
    python sampler\c5_compare.py --gguf "runs\c5\gguf_$r.jsonl" --hf "runs\c5\hf_$r.jsonl" --gguf-ppl $ppl `
        --hf-ppl "runs\c5\hf_$r.ppl.json" 2>$null | Select-String "C5|perplexity"
    $results["C5 $r"] = if ($LASTEXITCODE -eq 0) { "REPORTED" } else { "FAIL" }
}

Write-Host "`n================ summary ================"
$results.GetEnumerator() | ForEach-Object { Write-Host ("{0,-30} {1}" -f $_.Key, $_.Value) }
if ($results.Values -match "FAIL") { exit 1 } else { exit 0 }
