$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    & lake build VmemProofs
    if ($LASTEXITCODE -ne 0) { throw 'Submitted-paper supporting lemmas failed.' }
} finally { Pop-Location }
