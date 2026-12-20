"""Windows 5.1 console reader against temporary, synthetic state only."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = r"""
param([string]$PathToPanel, [string]$Fixture, [string]$Case)
$ErrorActionPreference = 'Stop'
$code = [IO.File]::ReadAllText($PathToPanel,[Text.Encoding]::UTF8)
$errs=$null
$tok=$null
$tree=[Management.Automation.Language.Parser]::ParseInput($code,[ref]$tok,[ref]$errs)
if ($errs.Count) {throw $errs[0].Message}
$fn=@($tree.FindAll({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Read-JsonSafe'},$true))
if ($fn.Count -ne 1) {throw 'Reader missing'}
. ([ScriptBlock]::Create($fn[0].Extent.Text))
$script:seen=0
$script:closed=$false
function ConvertFrom-Json {
    [CmdletBinding()]
    param([Parameter(ValueFromPipeline=$true)][string]$InputObject)
    process {
        $script:seen++
        $s=[IO.File]::Open($Fixture,'Open','Read','None')
        try { $script:closed=$true } finally { $s.Dispose() }
        if ($Case -eq 'swap') {
            [IO.File]::Replace("$Fixture.next",$Fixture,"$Fixture.previous")
        }
        Microsoft.PowerShell.Utility\ConvertFrom-Json -InputObject $InputObject -ErrorAction Stop
    }
}
$result=Read-JsonSafe $Fixture
if ($Case -in 'blank','missing') {
    if ($script:seen -ne 0 -or $null -ne $result) {throw 'invalid input'}
} else {
    if ($script:seen -ne 1 -or !$script:closed) {throw 'reader held the file during conversion'}
    if ($Case -eq 'bad') {
        if ($null -ne $result) {throw 'accepted broken JSON'}
    } elseif ($result.revision -ne 123 -or $result.transactions.Count -ne 1 -or $result.transactions[0].quantity -ne 11 -or $result.tag -cne '測試') {
        throw 'inconsistent snapshot'
    }
    $s=[IO.File]::Open($Fixture,'Open','Read','None')
    $s.Dispose()
}
[Console]::Out.WriteLine("PASS " + $Case)
"""


class PanelRead(unittest.TestCase):
    def run_case(self, case):
        original = dict(revision=123, transactions=[dict(quantity=11)], tag="測試")
        new = dict(revision=124,transactions=original["transactions"],tag="new")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"runtime.json"
            probe = path.with_name("read-test.ps1")
            probe.write_text(SCRIPT, encoding="utf-8-sig")
            if case=="swap":
                original["padding"]="1234567"*1000000
                path.with_suffix(".json.next").write_text(json.dumps(new), encoding="utf8")
            if case!="missing":
                payload={"blank":" \n","bad":'{"broken":['}.get(case,json.dumps(original,ensure_ascii=False))
                path.write_text(payload, encoding="utf-8-sig" if case=="bom" else "utf8")
            cmd=[shutil.which("powershell.exe"),"-NoProfile","-NonInteractive","-ExecutionPolicy","RemoteSigned",
                 "-File",str(probe),str(ROOT/"scripts/console_status.ps1"),str(path),case]
            p=subprocess.run(cmd,cwd=folder,capture_output=True,timeout=60,creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(p.returncode,0,p.stderr.decode("utf8","replace"))
            self.assertIn(("PASS "+case).encode(),p.stdout)
            if case=="swap":
                self.assertEqual(json.loads(path.read_bytes()),new)
                self.assertEqual(json.loads(path.with_suffix(".json.previous").read_bytes()),original)
            elif case=="missing":
                self.assertFalse(path.exists())
            else:
                self.assertEqual(path.read_text(encoding="utf-8-sig"),payload)

    def test_large_generation_can_be_replaced_while_converting(self):
        self.run_case("swap")

    def test_utf8_and_bom_snapshots_are_read_only(self):
        for key in ["normal","bom"]:
            with self.subTest(key=key):
                self.run_case(key)

    def test_missing_and_empty_are_not_valid_snapshots(self):
        for key in ["missing","blank"]:
            with self.subTest(key=key):
                self.run_case(key)

    def test_bad_json_leaves_reader_closed(self):
        self.run_case("bad")
