# Sync only code/configuration for the joint experiment. No generated artifacts.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$files = @(Get-ChildItem -LiteralPath baf_roi_joint -Filter *.py)
foreach ($name in @('.gitignore','baf_roi_heatmap_residual/__init__.py','baf_roi_heatmap_residual/model.py',
    'tests/test_joint_experiment.py','scripts/run_nymeria_joint.sh','docs/README_JOINT_EXPERIMENT.md')) {
    if (Test-Path -LiteralPath $name) { $files += Get-Item -LiteralPath $name }
}
$payload = @{}
foreach ($file in $files) {
    $rel = $file.FullName.Substring($PWD.Path.Length + 1).Replace('\','/')
    $payload[$rel] = [Convert]::ToBase64String([System.IO.File]::ReadAllBytes($file.FullName))
}
$encodedPayload = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes(($payload | ConvertTo-Json -Compress)))
$deployScript = @'
import json,base64
from pathlib import Path
root=Path('/home/tonic/Projects/NSTC/baf_roi_history6dof_v2').resolve()
for rel,data in json.loads(base64.b64decode('PAYLOAD_BASE64')).items():
 p=(root/rel).resolve()
 if not p.is_relative_to(root):raise ValueError(rel)
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_bytes(base64.b64decode(data))
 print('Updated',rel)
'@
$deployScript.Replace('PAYLOAD_BASE64',$encodedPayload) | ssh -o BatchMode=yes -o ConnectTimeout=15 tonic_lab python3 -B -
if ($LASTEXITCODE -ne 0) { throw 'Remote code sync failed.' }
