"""Only display functions. No keyboard hooks, task launch, or ADB."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import patrol_guard as guard


class Display(unittest.TestCase):
    def test_installed_differs_from_heartbeat_and_protection_is_not_resumed(self):
        src=r'''
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
$ErrorActionPreference='Stop'
$root=$PWD.Path
$file=Join-Path $root 'scripts/console_status.ps1'
$errors=$null
$t=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($file,[ref]$t,[ref]$errors)
if($errors){throw $errors[0].Message}
foreach($def in $ast.FindAll({param($s) $s -is [Management.Automation.Language.FunctionDefinitionAst] -and $s.Name -in 'Read-InstalledPatrolVersion','Format-ProtectionNotice'},$true)){
    . ([scriptblock]::Create($def.Extent.Text))
}
$record=@{kind='manual_wait';started=12.5;until=132.5}
[pscustomobject]@{
 installed=Read-InstalledPatrolVersion
 held=Format-ProtectionNotice $record $true
 running=Format-ProtectionNotice $record $false
 invalid=Format-ProtectionNotice @{kind='manual_wait';started=12;until=120} $true
 missing=Format-ProtectionNotice $null $true
}|ConvertTo-Json -Depth 3 -Compress
'''
        p=subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",src],
                         cwd=ROOT,check=True,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=24)
        data=json.loads(p.stdout.decode('utf-8-sig'))
        self.assertEqual(data["installed"]["code"],guard.code_fingerprint(ROOT/"tools"))
        self.assertIn('"'+data["installed"]["program"]+'"',(ROOT/"tools/sleep_cmd.py").read_text('utf8'))
        self.assertIn("已停止",data['held'])
        self.assertNotIn('自動',data['held'])
        self.assertIn('核對剩餘時間',data['running'])
        self.assertIn('尚未核實',data['invalid'])
        self.assertEqual(data['invalid'],data['missing'])
        text=(ROOT/"scripts/console_status.ps1").read_text("utf-8-sig")
        self.assertIn('上次心跳版本', text)
        self.assertIn('$hb.pid -eq $child.ProcessId',text)

if __name__=='__main__':
    unittest.main()
