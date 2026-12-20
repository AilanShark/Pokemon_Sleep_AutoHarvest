"""Exercise moved links, console input dispatch, and per-project scratch space."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
import tempfile
import subprocess
import shutil
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import sleep_cmd as cmd
import patrol_guard as guard

class LaunchRelocation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / '隔離 目錄' / 'Pokemon_Sleep_AutoHarvest-FullScreen'
        (self.root / 'scripts').mkdir(parents=True)

    def ps(self, script):
        output = subprocess.run(['powershell.exe','-NoProfile','-NonInteractive',
            '-ExecutionPolicy','Bypass','-Command',"$ErrorActionPreference='Stop';[Console]::OutputEncoding=[Text.Encoding]::UTF8;"+script],
            cwd=self.root, capture_output=True, encoding='utf-8-sig',errors='replace',
            creationflags=subprocess.CREATE_NO_WINDOW,timeout=55)
        self.assertEqual(output.returncode,0,output.stdout+output.stderr)
        self.assertNotIn("控制台發生錯誤", output.stdout)
        return output.stdout

    def test_moved_fullscreen_and_optional_links(self):
        # Open-source layout: make_shortcuts.ps1 creates three links that follow the folder.
        shutil.copy2(ROOT/'scripts/make_shortcuts.ps1', self.root/'scripts')
        for name in ['setup.ps1','控制台.ps1','start.ps1']:
            (self.root/name).write_text("throw 'not for execution'")
        result=self.ps(r"""
$ws=New-Object -ComObject WScript.Shell
& .\scripts\make_shortcuts.ps1 | Out-Null
$ps=Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
foreach($pair in @(@('首次設定.lnk','setup.ps1'),@('開啟控制台.lnk','控制台.ps1'),@('前景啟動巡場.lnk','start.ps1'))){
    $item=$ws.CreateShortcut((Join-Path $PWD $pair[0]))
    if($item.WorkingDirectory -ne $PWD.Path -or !$item.Arguments.EndsWith('"'+(Join-Path $PWD $pair[1])+'"') -or $item.TargetPath -ne $ps -or $item.Arguments -notmatch '-ExecutionPolicy Bypass'){throw $pair[0]}
}
'LINKS_OK'
""")
        self.assertIn('LINKS_OK',result)

    def test_panel_routes_open_folders_help_and_diagnose_inside_project(self):
        for name in ['控制台.ps1','scripts/control_panel.ps1','scripts/console_start.ps1','scripts/console_status.ps1']:
            shutil.copy2(ROOT/name,self.root/name)
        day=self.root/'patrol_data/runs'
        day.mkdir(parents=True)
        (self.root/'patrol_data/datasets/popups_and_events').mkdir(parents=True)
        (self.root/'docs').mkdir()
        guide=self.root/'docs/使用指南.md'
        guide.write_text('test',encoding='utf-8')
        # Setup markers only, so diagnose is offered. No real launcher, application or ADB code is present.
        for rel in ['patrol_data/config/setup_complete.json','patrol_data/config/devices.json','patrol_data/state/runtime.json']:
            (self.root/rel).parent.mkdir(parents=True,exist_ok=True)
            (self.root/rel).write_text('{}',encoding='utf-8')
        result=self.ps(r"""
$base=$PWD.Path
[void](New-Item -ItemType Directory -Path (Join-Path $base ('patrol_data\runs\'+(Get-Date -Format yyyy-MM-dd))))
$global:queue=[Collections.Generic.Queue[string]]::new()
foreach($key in @('6','7','8','9','','0')){$global:queue.Enqueue($key)}
function global:Read-Host {if ($global:queue.Count){return $global:queue.Dequeue()};return '0'}
function global:Clear-Host {}
function global:Get-CimInstance {}
function global:Start-Process {Write-Host ("OPEN "+$args[0]+" "+$args[1])}
function global:py.exe { Write-Host ("DIAG "+$PWD.Path+" "+($args -join ' ')) }
& .\控制台.ps1
""")
        self.assertIn('OPEN explorer.exe '+str(day),result)
        self.assertIn('OPEN explorer.exe '+str(self.root/'patrol_data/datasets/popups_and_events'),result)
        self.assertIn('OPEN notepad.exe "'+str(guide)+'"',result)
        self.assertIn('DIAG '+str(self.root)+' -3.12 -u '+str(self.root/'tools/sleep_cmd.py')+' --diagnose',result)

    def test_panel_refuses_start_and_diagnose_before_setup(self):
        for name in ['控制台.ps1','scripts/control_panel.ps1','scripts/console_start.ps1','scripts/console_status.ps1']:
            shutil.copy2(ROOT/name,self.root/name)
        result=self.ps(r"""
$global:queue=[Collections.Generic.Queue[string]]::new()
foreach($key in @('1','','2','','9','','0')){$global:queue.Enqueue($key)}
function global:Read-Host {if ($global:queue.Count){return $global:queue.Dequeue()};return '0'}
function global:Clear-Host {}
function global:Get-CimInstance {}
function global:Start-Process {Write-Host ("OPEN "+$args[0]+" "+$args[1])}
function global:py.exe { Write-Host 'DIAG' }
function global:powershell.exe { Write-Host ('PS '+($args -join ' ')) }
& .\控制台.ps1
""")
        self.assertEqual(result.count('尚未完成首次設定，沒有啟動任何程式。'),3)
        self.assertNotIn('DIAG',result)
        self.assertNotIn('start_background',result)
    def test_failed_pinch_transport_uses_local_scoped_scratch(self):
        phone=Mock(last_capture_at=cmd.time.monotonic())
        temp=self.root/'patrol_data/cache/pinch'
        def fail(args,**kw):
            self.assertEqual(Path(args[-2]).parent,temp)
            self.assertEqual(Path(args[-2]).read_bytes(),b'fixture')
            return Mock(returncode=1)
        with patch.object(guard,'DATA',self.root/'patrol_data'),patch.object(guard,'adb'), \
                patch.object(cmd.subprocess,'run',side_effect=fail) as fake, \
                self.assertRaisesRegex(guard.GuardError,'ZOOM_UNCONFIRMED'):
            cmd.Phone._send_pinch_frames(phone,[b'fixture'],[],[],recheck=lambda _:False)
        fake.assert_called_once()
        self.assertEqual(list(temp.iterdir()),[])
