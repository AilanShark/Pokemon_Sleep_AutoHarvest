# Windows PowerShell 5.1. Compile before the menu is shown, not during a selection.
if (-not ('PmsStop' -as [type])) {
$pmsStopSource = @'
using System;
using System.IO;
using System.Text;
using System.ComponentModel;
using System.Security.Cryptography;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

// An NTFS event is identified by volume, file ID, change/write time and bytes.
// The final rename acts on the verified open file, never a fresh path lookup.
public static class PmsStop {
    [StructLayout(LayoutKind.Sequential)] struct Info {
        public uint Attr, CreatedLo, CreatedHi, AccessLo, AccessHi, WrittenLo, WrittenHi;
        public uint Volume, SizeHi, SizeLo, Links, IdHi, IdLo;
    }
    [StructLayout(LayoutKind.Sequential)] struct Basic {
        public long Created, Access, Written, Changed;
        public uint Attr;
    }
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern SafeFileHandle CreateFile(string path, uint access, uint share, IntPtr sa,
                                            uint mode, uint flags, IntPtr template);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool GetFileInformationByHandle(SafeFileHandle h, out Info data);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool GetFileInformationByHandleEx(SafeFileHandle h, int kind, out Basic data, int size);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool SetFileInformationByHandle(SafeFileHandle h, int kind, IntPtr data, int size);

    public static string Read(string path, long cutoff, string expected, string archive) {
        bool retire = archive != null && archive.Length > 0;
        // OPEN_EXISTING + OPEN_REPARSE_POINT. Deny writers only during the final atomic rename.
        using (var h = CreateFile(path, retire ? 0x80010000u : 0x80000000u, retire ? 1u : 7u,
                                   IntPtr.Zero, 3, 0x00200000, IntPtr.Zero)) {
            if (h.IsInvalid) {
                int error = Marshal.GetLastWin32Error();
                if (!retire && (error==2 || error==3)) return "absent";
                throw new Win32Exception(error);
            }
            Info info;
            Basic before, after;
            int size = Marshal.SizeOf(typeof(Basic));
            if (!GetFileInformationByHandle(h,out info) || !GetFileInformationByHandleEx(h,0,out before,size))
                throw new Win32Exception(Marshal.GetLastWin32Error());
            if ((info.Attr & 0x410)!=0 || info.Links!=1) throw new IOException("STOP is not a single local file");
            if (before.Changed>cutoff || before.Written>cutoff) throw new IOException("STOP changed after selection");
            using (var stream = new FileStream(h, FileAccess.Read))
            using (var sha = SHA256.Create()) {
                string hash = BitConverter.ToString(sha.ComputeHash(stream)).Replace("-","");
                if (!GetFileInformationByHandleEx(h,0,out after,size)) throw new Win32Exception(Marshal.GetLastWin32Error());
                if (before.Changed!=after.Changed || before.Written!=after.Written) throw new IOException("STOP changed during read");
                string token = String.Format("{0:X8}-{1:X8}{2:X8}-{3}-{4}-{5}", info.Volume,info.IdHi,info.IdLo,
                                             before.Changed,before.Written,hash);
                if (!retire) return token;
                if (expected!=token) throw new IOException("STOP identity changed");
                // FILE_RENAME_INFO with no replacement and an absolute destination.
                byte[] name=Encoding.Unicode.GetBytes(archive);
                int start=IntPtr.Size*2+4, length=start+name.Length+2;
                IntPtr block=Marshal.AllocHGlobal(length);
                try {
                    Marshal.Copy(new byte[length],0,block,length);
                    Marshal.WriteInt32(block,start-4,name.Length);
                    Marshal.Copy(name,0,IntPtr.Add(block,start),name.Length);
                    if (!SetFileInformationByHandle(h,3,block,length)) throw new Win32Exception(Marshal.GetLastWin32Error());
                } finally { Marshal.FreeHGlobal(block); }
                return token;
            }
        }
    }
}
'@
$pmsSha = [Security.Cryptography.SHA256]::Create()
try {
    $pmsSrcHash = [BitConverter]::ToString($pmsSha.ComputeHash([Text.Encoding]::UTF8.GetBytes($pmsStopSource))).Replace('-','').Substring(0,24)
} finally { $pmsSha.Dispose() }
$pmsCachedDll = Join-Path ([IO.Path]::GetTempPath()) "PmsStop-$pmsSrcHash.dll"
if (Test-Path -LiteralPath $pmsCachedDll) {
    try { Add-Type -LiteralPath $pmsCachedDll -ErrorAction Stop } catch {}
}
if (-not ('PmsStop' -as [type])) {
    $pmsTmpDll = "$pmsCachedDll.$PID.$([guid]::NewGuid().ToString('N')).tmp.dll"
    try {
        Add-Type -TypeDefinition $pmsStopSource -OutputAssembly $pmsTmpDll -ErrorAction Stop
        if (!(Test-Path -LiteralPath $pmsCachedDll)) {
            try { [IO.File]::Move($pmsTmpDll, $pmsCachedDll) } catch {}
        }
        if (Test-Path -LiteralPath $pmsCachedDll) {
            Add-Type -LiteralPath $pmsCachedDll -ErrorAction Stop
        }
    } catch {} finally {
        if (Test-Path -LiteralPath $pmsTmpDll) { Remove-Item -LiteralPath $pmsTmpDll -Force -ErrorAction SilentlyContinue }
    }
}
if (-not ('PmsStop' -as [type])) {
    Add-Type -TypeDefinition $pmsStopSource
}
}

function Get-ConsoleChain {
    $all = @(Get-CimInstance Win32_Process -Filter "Name='powershell.exe' OR Name='pwsh.exe' OR Name='python.exe' OR Name='py.exe' OR Name='pythonw.exe'" -ErrorAction Stop)
    @($all | Where-Object {
        ($_.Name -match '^(py|pythonw?)\.exe$' -and $_.CommandLine -match 'sleep_(supervisor|cmd)\.py') -or
        ($_.Name -match '^(powershell|pwsh)\.exe$' -and $_.CommandLine -like '*run_background.ps1*' -and
         $_.CommandLine.IndexOf($root, [StringComparison]::OrdinalIgnoreCase) -ge 0)
    })
}

function Read-PmsSharedJson([string]$Path) {
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    $stream = [IO.File]::Open($Path,'Open','Read',$share)
    try {
        $reader = [IO.StreamReader]::new($stream,[Text.Encoding]::UTF8,$true)
        try { return ($reader.ReadToEnd() | ConvertFrom-Json) }
        finally { $reader.Dispose() }
    } finally { $stream.Dispose() }
}

function Test-ConsoleRunning($chain, [int]$runner) {
    $wrap = @($chain | Where-Object { $_.Name -match '^(powershell|pwsh)\.exe$' })
    $py = @($chain | Where-Object { $_.Name -eq 'py.exe' })
    $sup = @($chain | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'sleep_supervisor\.py' })
    $child = @($chain | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'sleep_cmd\.py' })
    if ($chain.Count -ne 4 -or $wrap.Count -ne 1 -or $py.Count -ne 1 -or $sup.Count -ne 1 -or $child.Count -ne 1 -or
        ($runner -and $wrap[0].ProcessId -ne $runner) -or $py[0].ParentProcessId -ne $wrap[0].ProcessId -or
        $sup[0].ParentProcessId -ne $py[0].ProcessId -or $child[0].ParentProcessId -ne $sup[0].ProcessId) { return $false }
    try {
        $hb = Read-PmsSharedJson $heartbeatPath
        $s = Read-PmsSharedJson (Join-Path $data 'state\supervisor.json')
        $age = ([DateTimeOffset]::UtcNow - [DateTimeOffset]::Parse($hb.updated_at)).TotalSeconds
        return ($hb.state -eq 'running' -and $age -ge 0 -and $age -lt 30 -and $hb.pid -eq $child[0].ProcessId -and
                $s.pid -eq $hb.pid -and $s.job -and $s.job -eq $hb.job -and $hb.code -and $s.code -eq $hb.code -and
                $hb.rules_sha256 -and $s.rules_sha256 -eq $hb.rules_sha256 -and $s.snapshot -and
                $child[0].CommandLine.IndexOf($s.snapshot, [StringComparison]::OrdinalIgnoreCase) -ge 0)
    } catch { return $false }
}

function Write-ConsoleEvent([string]$stage, [string]$message) {
    $record = [ordered]@{ at=[DateTimeOffset]::Now.ToString('o'); selection=$request; stage=$stage; message=$message }
    [IO.File]::AppendAllText($trace, ($record | ConvertTo-Json -Compress) + [Environment]::NewLine, [Text.UTF8Encoding]::new($false))
    Write-Host $message
}

function Assert-ConsoleStop([string]$expected) {
    if ([PmsStop]::Read($stop,$cutoff,'','') -ne $expected -or [PmsStop]::Read($q,$cutoff,'','') -ne $qToken) {
        throw 'STOP 或 Q 已變更，保留最新要求並取消本次啟動。'
    }
    if (![Console]::IsInputRedirected -and [Console]::KeyAvailable) {
        $key = [Console]::ReadKey($true)
        if ($key.Key -eq 'Q') {
            & (Join-Path $scripts 'control_background.ps1') -Action stop
            throw '收到 Q，取消本次啟動。'
        }
        if ($key.KeyChar -eq '0') { $script:exitAfterStart = $true }
    }
}

function Start-ConsoleFresh([long]$cutoff) {
    $ErrorActionPreference = 'Stop'
    $lease = $null
    $locks = Join-Path $data 'locks'
    $request = [guid]::NewGuid().ToString('N')
    $stop = Join-Path $control 'STOP'
    $q = Join-Path $control 'USER_Q'
    $records = Join-Path $data 'state\console_starts'
    $trace = Join-Path $records "$request.jsonl"
    $phase = '讀取選擇當下的停止狀態'
    try {
        foreach ($dir in @($data,$control,$records,$locks)) {
            $null = New-Item -ItemType Directory -Force -Path $dir
            if ((Get-Item -LiteralPath $dir -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "拒絕重新導向的目錄 $dir" }
        }
        $token = [PmsStop]::Read($stop,$cutoff,'','')
        $qToken = [PmsStop]::Read($q,$cutoff,'','')
        Write-ConsoleEvent 'selected' "控制台選項 1，新循環。STOP=$token，Q=$qToken"
        $phase = '取得單一啟動權'
        $lease = [IO.File]::Open((Join-Path $locks 'startup.lock'),'OpenOrCreate','ReadWrite','None')
        $phase = '核對舊程序與控制鎖'
        $clock = [Diagnostics.Stopwatch]::StartNew()
        while ($true) {
            Assert-ConsoleStop $token
            $chain = @(Get-ConsoleChain)
            if ($chain.Count -and $token -eq 'absent') {
                if (Test-ConsoleRunning $chain 0) { Write-ConsoleEvent 'existing' '已有唯一健康背景工作，保留原進度，不重複啟動。' }
                else { Write-ConsoleEvent 'busy' '已有執行或復原中的程序，未重複啟動，請查看狀態。' }
                return
            }
            if (!$chain.Count) {
                $probes = @()
                try {
                    foreach ($file in @('background.lock','supervisor.lock','account-main-account.input.lock','device-mumu-0-fs.input.lock')) {
                        $probes += [IO.File]::Open((Join-Path $locks $file),'OpenOrCreate','ReadWrite','None')
                    }
                    if (Get-ChildItem -LiteralPath $locks -Filter '*.owner.json' -File) { throw '仍有控制權標記，未解除 STOP。' }
                    Assert-ConsoleStop $token
                    if ($token -ne 'absent') {
                        $phase = '核實並歸檔原 STOP'
                        $archive = Join-Path $records "$request.STOP"
                        $reason = ([IO.File]::ReadAllText($stop)).Trim()
                        if (!$reason -or $reason -match '^stop_background\s') { $reason = "停止原因未取得。$reason" }
                        Write-ConsoleEvent 'before' "解除前 STOP=$token，原始內容 $reason，預定歸檔 $archive"
                        Assert-ConsoleStop $token
                        $null = [PmsStop]::Read($stop,$cutoff,$token,$archive)
                        Write-ConsoleEvent 'retired' "原 STOP 已歸檔 $archive，本次解除授權已用完。"
                    }
                    break
                } catch [IO.IOException] {
                    if ($phase -ne '核對舊程序與控制鎖' -or ($_.Exception.HResult -band 65535) -notin @(32,33)) { throw }
                } finally { foreach ($probe in $probes) { $probe.Dispose() } }
            }
            if ($clock.Elapsed.TotalSeconds -gt 120) { throw '舊程序或控制鎖未釋放，未啟動。' }
            Start-Sleep -Milliseconds 500
        }
        $phase = '建立背景工作'
        Assert-ConsoleStop 'absent'
        $qHash = ($qToken -split '-')[-1].ToLowerInvariant()
        $runner = & (Join-Path $scripts 'start_background.ps1') -ConsoleLease $lease -ExpectedQ $qHash
        if ($runner -isnot [int] -or $runner -le 0) { throw "未取得新背景 PID。$runner" }
        Write-ConsoleEvent 'created' "已建立背景 PID $runner，正在核實唯一程序鏈與巡場心跳。"
        $phase = '核實新工作'
        $clock.Restart()
        while ($true) {
            Assert-ConsoleStop 'absent'
            $chain = @(Get-ConsoleChain)
            if ((Test-Path -LiteralPath (Join-Path $control 'PAUSE')) -or (Test-Path -LiteralPath (Join-Path $control 'USER_P'))) {
                Write-ConsoleEvent 'paused' '保留人工暫停，尚未確認巡場。'
                return
            }
            if (Test-Path -LiteralPath (Join-Path $data 'state\protected_wait.json')) {
                Write-ConsoleEvent 'protected' '保留 120 秒禁觸保護，背景工作等待重新核實，尚未確認巡場。'
                return
            }
            if (Test-ConsoleRunning $chain $runner) {
                Assert-ConsoleStop 'absent'
                Write-ConsoleEvent 'running' "背景啟動成功，唯一程序鏈 PID $($chain.ProcessId -join ', ')，巡場心跳正常。"
                return
            }
            if ($clock.Elapsed.TotalSeconds -gt 5 -and $runner -notin $chain.ProcessId) { throw "背景 PID $runner 已退出。" }
            if ($clock.Elapsed.TotalSeconds -gt 90) { throw '尚未確認唯一程序鏈與正常心跳，請查看背景紀錄，勿重複啟動。' }
            Start-Sleep -Seconds 1
        }
    } catch {
        $why = "$phase 失敗。$($_.Exception.Message)"
        try { Write-ConsoleEvent 'failed' $why } catch { Write-Host $why -ForegroundColor Red }
    } finally { if ($lease) { $lease.Dispose() } }
}
