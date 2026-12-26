<#
  test_live.ps1 - live verification of the WHO DON prototype changes.

  Runs the six real-project checks in order against the live Pinecone
  index and AROHA's own retrieval code, then prints one PASS/FAIL summary.

      .\test_live.ps1        # exit 0 = all passed, 1 = something failed

  Steps 1-3 and 5-6 run from this folder; step 4 runs from Aroha/Aroha
  (under `python -c`, python-dotenv searches from the current folder, so
  it only finds PC_API_Key when the current folder is Aroha/Aroha).

  Everything is READ-ONLY: steps 1-4 only query; step 5 stops at the
  safety gate before any network access. Total ~30-60 s (the embedding
  model loads fresh in the query steps).

  Namespace counts are pinned to the 2026-10-07 ingestion
  (who_don = 3,155 / __default__ = 27,108) - update them if you re-ingest.
#>

$here = $PSScriptRoot
$arohaDir = Join-Path (Split-Path $here -Parent) "Aroha\Aroha"

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "[FAIL] python not found on PATH" -ForegroundColor Red
    exit 1
}
if (-not (Test-Path (Join-Path $arohaDir "return_context.py"))) {
    Write-Host "[FAIL] AROHA folder not found: $arohaDir" -ForegroundColor Red
    exit 1
}

$steps = @(
    @{
        Name = "Index state (who_don vs India)"
        Dir  = $here
        Code = @'
import os, rag_bridge
from pinecone import Pinecone
ns = Pinecone(api_key=os.environ['PC_API_Key']).Index('aroha-db').describe_index_stats().namespaces
counts = {k: v.vector_count for k, v in ns.items()}
assert counts.get('who_don') == 3155, 'who_don expected 3155, got %s' % counts
assert counts.get('__default__') == 27108, 'India __default__ expected 27108, got %s' % counts
print('RESULT:', counts)
'@
    },
    @{
        Name = "40 KB metadata fix (live fetch)"
        Dir  = $here
        Code = @'
import os, rag_bridge as rb
from pinecone import Pinecone
vid = 'who-don:2024-DON522'
v = Pinecone(api_key=os.environ['PC_API_Key']).Index('aroha-db').fetch(ids=[vid], namespace='who_don').vectors[vid]
meta = rb.metadata_size_bytes(v['metadata'])
assert meta <= rb.METADATA_MAX_BYTES, 'metadata %d B exceeds %d B' % (meta, rb.METADATA_MAX_BYTES)
h = rb.hydrate_match({'metadata': v['metadata']})
assert h['hydrated'], 'hydration failed - full report not found by stable ID'
full = len(h['text'].encode('utf-8'))
assert full > 40960, 'full text only %d B (expected > 40 KB)' % full
print('RESULT: metadata %d B of 40960 B -> hydrated %d B' % (meta, full))
'@
    },
    @{
        Name = "Live search with hydration"
        Dir  = $here
        Code = @'
import rag_bridge as rb
c = rb.return_who_context('cholera outbreak')
assert c != 'query_error', 'no matches >= 0.2 for cholera outbreak'
lines = c.splitlines()
assert len(c) > 5000, 'context suspiciously short: %d chars' % len(c)
assert lines and lines[0].startswith('Title:'), 'unexpected first line: %r' % (lines[0][:50] if lines else '')
print('RESULT: %d chars hydrated | %s' % (len(c), lines[0][:60]))
'@
    },
    @{
        Name = "India isolation (return_context)"
        Dir  = $arohaDir
        Code = @'
from return_context import return_context
out = str(return_context('dengue cases in Tamil Nadu'))
assert 'WHO Disease Outbreak News' not in out, 'WHO records leaked into India retrieval!'
lines = out.splitlines()
print('RESULT: no WHO leak | %s' % (lines[0][:60] if lines else out[:60]))
'@
    },
    @{
        Name = "India retrieval (who_don query)"
        Dir  = $here
        Code = @'
import rag_bridge as rb
c = rb.return_who_context('nipah outbreak India')
assert c != 'query_error', 'no matches for nipah India'
lines = c.splitlines()
first = next((ln for ln in lines if ln.startswith('Title:')), '')
assert 'nipah' in first.lower(), 'top match is not a Nipah report: %s' % first[:60]
assert len(c) > 5000, 'context suspiciously short: %d chars' % len(c)
print('RESULT: %d chars hydrated | top: %s' % (len(c), first[:60]))
'@
    },
    @{
        Name = "Safety gate (upsert blocked)"
        Dir  = $here
        Code = @'
from rag_bridge import upsert_to_pinecone
try:
    upsert_to_pinecone([], enable=False)
except RuntimeError as exc:
    assert 'disabled' in str(exc).lower(), 'unexpected error: %s' % exc
    print('RESULT: gate raised RuntimeError - ingestion blocked without enable=True')
else:
    raise AssertionError('gate did NOT raise - ingestion could run by accident')
'@
    }
)

$results = New-Object System.Collections.Generic.List[object]
$n = $steps.Count

for ($i = 0; $i -lt $n; $i++) {
    $s = $steps[$i]
    Write-Host ("[{0}/{1}] {2} ... " -f ($i + 1), $n, $s.Name) -NoNewline

    Push-Location $s.Dir
    try {
        $out = (& python -c $s.Code 2>&1 | Out-String)
        $exit = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }

    $resultLine = (($out -split "`r?`n") |
        Where-Object { $_ -match '^\s*RESULT:' } |
        Select-Object -First 1)
    $ok = ($exit -eq 0) -and ($null -ne $resultLine)

    if ($ok) {
        Write-Host "PASS" -ForegroundColor Green
        $detail = ($resultLine -replace '^\s*RESULT:\s*', '')
        Write-Host ("      " + $detail)
    }
    else {
        Write-Host "FAIL" -ForegroundColor Red
        $lines = ($out -split "`r?`n") | Where-Object { $_.Trim() -ne "" }
        if ($lines) {
            $detail = (($lines | Select-Object -Last 2) -join " | ")
        }
        else {
            $detail = "no output (exit $exit)"
        }
        Write-Host ("      " + $detail) -ForegroundColor Red
    }

    $results.Add([pscustomobject]@{ Name = $s.Name; Ok = $ok; Detail = $detail })
}

Write-Host ""
Write-Host "==== LIVE TEST SUMMARY ===="
$failed = 0
foreach ($r in $results) {
    if ($r.Ok) {
        Write-Host ("[PASS] {0,-38} {1}" -f $r.Name, $r.Detail) -ForegroundColor Green
    }
    else {
        $failed++
        Write-Host ("[FAIL] {0,-38} {1}" -f $r.Name, $r.Detail) -ForegroundColor Red
    }
}
Write-Host ""

if ($failed -eq 0) {
    Write-Host ("ALL {0} LIVE CHECKS PASSED" -f $results.Count) -ForegroundColor Green
    exit 0
}
Write-Host ("{0} of {1} checks FAILED" -f $failed, $results.Count) -ForegroundColor Red
exit 1
