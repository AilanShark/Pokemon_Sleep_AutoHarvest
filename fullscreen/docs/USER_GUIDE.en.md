# User guide (FullScreen landscape edition)

[繁體中文](使用指南.md)

This guide explains how to install, set up and use the Pokémon Sleep AutoHarvest FullScreen landscape edition on your own Windows PC. The full behaviour rules are in [AGENTS.md](../AGENTS.md) (Traditional Chinese).

> This is an unofficial tool. Using automation may violate the game's terms of service. Use it at your own risk.

The console and the setup wizard are in Traditional Chinese. Menu keys and messages are explained below.

## Contents

1. [Preparation](#1-preparation)
2. [Installation](#2-installation)
3. [MuMu and ADB](#3-mumu-and-adb)
4. [First-run setup wizard](#4-first-run-setup-wizard)
5. [Console](#5-console)
6. [Status meanings and the details window](#6-status-meanings-and-the-details-window)
7. [Start, stop and supervision](#7-start-stop-and-supervision)
8. [Features and settings](#8-features-and-settings)
9. [Offline tests](#9-offline-tests)
10. [Troubleshooting](#10-troubleshooting)
11. [Testing on another PC](#11-testing-on-another-pc)

---

## 1. Preparation

| Item | Notes |
|---|---|
| Windows | Windows 10 or 11 (developed and verified on Windows 11). |
| Windows PowerShell 5.1 | Built into Windows; PowerShell 7 is not needed. |
| Python 3.12 | Windows installer from python.org; tick "Add python.exe to PATH" and keep the default py launcher. |
| Windows OCR, Traditional Chinese | Settings → Time & language → Language & region → add "Chinese (Taiwan)", then install "Optical character recognition" in its language options. |
| MuMu Player | Enable Root and ADB. Verified on MuMu Player Global: the game opens on a separate Android display of MuMu, 2304×1440 (16:10), DPI 360. |
| Pokémon Sleep | Traditional Chinese interface, signed in and able to reach the camp (verified on 3.10.0). |
| Disk space | Long runs keep adding logs and screenshots under `patrol_data\runs\`. Keep tens of GB free and remove old logs yourself from time to time. |

## 2. Installation

1. Download the [v1.0.0 landscape ZIP](https://github.com/AilanShark/Pokemon_Sleep_AutoHarvest/releases/tag/fullscreen-v1.0.0), extract it and open the folder containing `setup.ps1`. If you downloaded the entire repository ZIP, use its `fullscreen/` folder, not the portrait edition at the root.
2. Open Windows PowerShell in that folder and run first-time setup (section 4). The wizard checks dependencies and offers to install missing packages. You can also run `py -3.12 -m pip install -r requirements.txt` yourself.
3. For shortcuts, run `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\make_shortcuts.ps1`. It creates Setup, Open Console and Foreground Patrol shortcuts in this folder. Re-create them if you move the folder.

You do not need to unblock the entire folder. The launch scripts handle the download mark on the OCR script; do not change your system execution policy.

> On Windows 11, right-click → "Run with PowerShell" does not bypass the execution policy and closes immediately under the default policy. Use the shortcuts or the `powershell -NoProfile -ExecutionPolicy Bypass -File ...` commands above. This project never changes the system execution policy.

## 3. MuMu and ADB

1. In the MuMu multi-instance manager, create or pick an instance and enable **Root** and **ADB connection**.
2. Start the instance, install Pokémon Sleep, set the game language to Traditional Chinese, sign in, and reach the camp once.
3. ADB: the program looks for `fullscreen\platform-tools\adb.exe`, the configured `adb_path`, `adb` on PATH, the Android SDK, `C:\platform-tools\adb.exe`, and the `adb.exe` bundled with MuMu, in that order. MuMu's copy usually works; you can also extract Google's Android platform-tools into `fullscreen\platform-tools\`.
4. Each MuMu instance has its own ADB port (for example `127.0.0.1:16384`), recorded in `vms\<instance>\configs\vm_config.json` under the MuMu installation. The setup wizard reads it for you.
5. Landscape display: at start-up the program finds the Android display that holds the game. Only when its state does not match, it sets "ignore orientation request", "fixed to user rotation" and a rotation lock on that display so the game shows in 16:10 landscape. It never changes MuMu's own resolution or DPI, or Display 0. If your MuMu puts the game on Display 0, the program only checks it and stops safely if it is not landscape.

## 4. First-run setup wizard

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

or double-click the "首次設定" shortcut, or choose **S** in the console.

The wizard:

1. Makes sure this folder's program is not running (you cannot reconfigure while it runs). If it finds an automation program from another folder, it warns you not to choose the emulator that program uses.
2. Checks Python 3.12, the Python packages (offers to install missing ones with pip) and Traditional Chinese Windows OCR.
3. Finds adb.exe; if none is found, enter the full path.
4. Lists the devices from `adb devices` and the ports of each MuMu instance; enter the number of the one to control. Only `host:port` entries (for example `127.0.0.1:16384`) are accepted. For a MuMu port that is not connected yet, it runs `adb connect` once if you agree.
5. Reads the device: model, Android version, whether ADB runs as root, whether Pokémon Sleep is installed and its version, and the display sizes.
6. Asks whether to enable "reload the camp through the Pokémon page" (on by default, see section 8).
7. Shows what it will write and, after you confirm, writes:
   - `patrol_data\config\devices.json`: your device settings (made from `devices.template.json`).
   - `patrol_data\config\user_settings.json`: feature switches.
   - `patrol_data\config\setup_complete.json`: completion marker and any open problems.
   - `patrol_data\state\runtime.json`: created once (an existing file is kept).

The wizard never starts the game, never taps the screen, and never changes emulator, Android or Windows settings.

To only check the environment without writing files:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 --check
```

Until the setup is complete, console options 1, 2 and 9 and `start.ps1` refuse to start.

## 5. Console

Double-click "開啟控制台", or run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\控制台.ps1
```

The main screen shows only the current status and a short note, for example:

```
  運行中（正在執行巡場、收穫或其他例行作業）
```

| Key | Function |
|---|---|
| 1 | Start in the background: if a STOP marker exists, verify and archive the STOP that existed when you chose this, then start a new 0/4 cycle (the sale journal, research records and manual pauses are kept). |
| 2 | Start in the background: with no STOP marker, continue the unfinished cycle with `--resume`. |
| 3 | Pause / resume (toggles the manual PAUSE). A pause never resumes by itself. |
| 4 | Stop normally (creates STOP; the patrol and supervisor end safely). |
| 5 | Show the last 25 log lines. |
| L | Live log (colour-coded, updates every second; Q or Esc to return). |
| 6 | Open today's run folder. |
| 7 | Open the dialog and anomaly screenshot folder. |
| 8 | Open the user guide (Traditional Chinese). |
| 9 | No-input diagnosis: connects, runs startup checks and captures a frame without tapping or dragging the game. Startup checks can still initialize the game display or Android compatibility settings. Use only while patrol is stopped. |
| D | Details: opens a separate window with the full information (section 6). |
| S | First-run setup / reconfigure. Not available while the background program runs. |
| R | Refresh. |
| 0 | Leave the console (the background program keeps running). |

## 6. Status meanings and the details window

### Main screen status

| Status (shown in Chinese) | Meaning |
|---|---|
| 運行中 Running | Patrolling, harvesting or doing other routine work. |
| 啟動中 Starting | Initialising, connecting to the device or checking the environment. |
| 保護等待中 Protection wait | Suspected manual input (no touch for a fixed 120 s), another app in front, or a no-touch protection timer; the screen is re-checked automatically afterwards. |
| 自動復原中 Auto recovery | A temporary error; it resumes after a wait, or the supervisor restarts the patrol. |
| 人工等待中 Manual pause | Paused by you (P or option 3); it does not resume by itself. Choose 3 to resume. |
| 錯誤中 Error | Safety stop or abnormal pause; check the reason (option D or 5). |
| 裝置離線 Device offline | The configured emulator cannot be reached; make sure MuMu is running. |
| 已停止 Stopped | Not running (STOP marker, finished the requested cycles, or not started). |

The status comes only from the program's own records: whether the patrol and supervisor processes exist, the heartbeat state and reason, the PAUSE/STOP markers and the no-touch protection file.

### Details window (option D)

The separate window refreshes every 3 seconds; press R to refresh now, Q or Esc to close. It shows:

- Current status and note.
- Patrol PID, supervisor PID, connected device.
- Running (or installed) version, code fingerprint, consecutive Resets.
- Last state, update time, total steps and inputs, reason.
- Patrol progress: cycle number, completed laps, verified direction stages, cycle status.
- Sale in progress, the most recent sale, the most recent bag check (space available, nothing sold), and the latest cancelled-sale reason.
- Research with friends: latest completed slot and result, fixed schedule.
- No-touch protection record, PAUSE/STOP markers.
- Device settings (profile, model, ADB address).

## 7. Start, stop and supervision

### Background (recommended)

1. Open MuMu and the game and stay on the camp screen.
2. In the console choose **1** (new cycle) or **2** (continue).
3. The background program is `scripts\run_background.ps1` → `tools\sleep_supervisor.py` (supervisor) → the patrol (a code snapshot of `sleep_cmd.py`). It has no window.
4. Choose **4** to stop normally and **3** to pause or resume.

### Foreground

Double-click "前景啟動巡場" or run `start.ps1`: the log shows in the window; press **P** to pause or resume and **Q** (or Ctrl+C) to stop.

### Supervisor

- The supervisor uses a 30-second cooldown for ordinary program errors or hangs, a fixed 120-second no-input wait for suspected manual input, and 60/120/180-second backoff for safety or fingerprint rechecks. Individual stages still have retry limits. User pauses and stops are not overridden.
- A user stop (Q, Ctrl+C, STOP) is never restarted, and a manual pause (P, PAUSE) is never lifted automatically.
- Only one program may control the emulator on a PC: if a patrol or supervisor from another folder is running, the launcher refuses to start.

## 8. Features and settings

### Patrol

- **Four laps per cycle, with vertical movement only.** A lap starts and ends at the camp centre: centre → top edge → centre → bottom edge → centre. Viewed from the top edge, the repeating path is top → centre → bottom → centre → top. Initial positioning does not count as a lap. A lap counts only after returning to the centre and verifying that stop.
- Uses fixed terrain to verify zoom, horizontal alignment and endpoints. Moving shadows, leaves and camera rebound do not establish movement. In the tested setup, Greengrass Isle can use the default zoom; Taupe Hollow can use an anti-rebound zoom only with matching calibration. After a skill or transition moves the camera, the program waits for a stable view and repositions without reusing invalid coordinates.

Drags use the same X for the start and end points, and turning requires real edge evidence. The next cycle starts automatically.

**Island testing:** The landscape edition has been tested live on Greengrass Isle. The package includes recognition assets for other islands, but an asset or an offline recognition check does not establish that landscape patrol, collection and camera calibration all passed live testing on that island.

### Helping, candy and drops

- Identifies which helper owns a bubble and taps the helper rather than the bubble itself. After a help it collects with two horizontal rows of verified taps, then checks fresh frames for leftover drops. After a main skill moves the view, it waits and repositions first. Candy bubbles do not trigger the two rows. It defers obscured or uncertain targets rather than tapping blindly.

### Ingredient bag and sale

- Sells only when a full or over-capacity bag blocks pickup, or a clear prompt says the bag blocked a main skill. Reads capacity as X/Y rather than assuming 800. Each sale is 11 units, excludes Slowpoke Tail, and checks quantity and the difference in holdings. Unclear transactions are reconciled rather than resent.
- From the holdings-sorted list, chooses a verified non-tail ingredient with at least 11 units. Usually it starts at 1 and presses “+10” once; the final screen still has to show 11 and a matching difference. The local pre-sale notification must also be confirmed, or the sale is cancelled.
- Handles one sale per event and returns to camp. A new sale requires another confirmed blockage. The quantity is not configurable.

### Research with friends

- Due daily at 00, 04, 08, 12, 16 and 20 Taiwan time. Processes the latest due slot when safe, collects existing rewards, and does not manage friends or claim a recorded receipt twice. It can close a verified list of Ingredient Ticket S rewards already received; it never spends a ticket.
- At most three attempts per slot, at least 120 seconds apart; no Windows Task Scheduler job is needed.

### Reload the camp through the Pokémon page

- With automatic reload enabled, the program can return through the bottom-left Pokémon page when conditions are met, including to reload unconfirmed drops. A separate verified recovery path can restore the default camera if persistent main-skill zoom blocks station patrol. It does not open the page every lap or on every rebound.
- On by default (same as the original). You can turn it off in the setup wizard; it is stored as `pokemon_reload_auto` in `patrol_data\config\user_settings.json`.

### Start options (advanced)

| Option | Meaning |
|---|---|
| `--resume` | Continue the unfinished cycle. |
| `--cycles N` | Stop after N cycles (default: unlimited). |
| `--diagnose` | Run the no-input diagnostic and exit (see option 9 in section 5). |
| `--pokemon-reload-auto` | Enable reloading the camp through the Pokémon page (the background launcher adds it according to your setting). |

In the foreground you can add them after `start.ps1`, for example `.\start.ps1 --cycles 1`.

### Settings files

| File | Content |
|---|---|
| `patrol_data\config\devices.json` | Device settings (made by setup; personal data, do not upload). |
| `patrol_data\config\devices.template.json` | Device template (recognition baseline, landscape parameters, safe zone). |
| `patrol_data\config\user_settings.json` | Feature switches (made by setup). |

## 9. Offline tests

`tests\` contains regression tests that run without an emulator, using recorded game screens and simulated devices. They never connect to or control a device. Use the bundled runner (from the folder that holds `start.ps1`):

```powershell
py -3.12 -B tests\run_offline_tests.py
```

The runner copies the program and test data to a temporary folder under `%TEMP%`, puts the fixed test device profile (`tests\fixtures\oss\devices.json`) there, runs each test module, and deletes the folder afterwards. Your own `devices.json`, state files, logs and screenshots are never read or changed, and the result does not depend on the emulator you configured. Each module runs in its own process that refuses to start adb, MuMu tools, the patrol or supervisor programs, and refuses writes outside the temporary folder.

A full run takes about 20 to 40 minutes. To run selected modules:

```powershell
py -3.12 -B tests\run_offline_tests.py test_fs_bag_flow test_oss_setup_wizard
```

Exit code 0 means everything passed. Add `--keep` to keep the temporary folder and read each module's detailed output.

Notes:

- `tests\oss_excluded.json` lists the tests that are not run, with the reason: most replay the author's private live recordings (many raw screenshots, not published); a few are legacy portrait-era tests that do not match the current settings, or tests that actually start background services; some modules are shipped only as shared code.
- To keep the download small, only test modules with small test data are included. Replay tests built on many live game screens are not included.
- Console tests that actually start background processes, or stop or hand over a running program, are not included either; verify those by real use on your PC.
- Passing offline tests is not a live verification.

## 10. Troubleshooting

| Message or symptom | What to do |
|---|---|
| Window closes immediately | Use the shortcuts or `powershell -NoProfile -ExecutionPolicy Bypass -File ...`. |
| 尚未完成首次設定，未啟動 (setup not complete) | Run `setup.ps1` or console option S. |
| `Runtime absent; use init` | The state file is missing. Stop normally, then run `setup.ps1` or console option S so the wizard initializes it. Do not use the portrait edition's manual `patrol_guard.py init` workflow. |
| Another automation program is running | Only one copy per PC. Stop the other one first. |
| `ADB_NOT_FOUND` | Extract platform-tools into `fullscreen\platform-tools\`, or enter the adb.exe path in setup. |
| `MUMU_PORT_NOT_READY`, `ADB_NOT_CONNECTED` | The MuMu instance is not running or still booting. The program waits up to 180 s after it starts. |
| `DEVICE_MISMATCH` | The port or model does not match the settings (for example the wrong instance). Run setup again. |
| `unauthorized` | Allow USB debugging in the emulator, or turn MuMu's ADB connection off and on. |
| `DISPLAY_AMBIGUOUS`, `DISPLAY_UNAVAILABLE` | No unique game display. Make sure the game is open; the program searches again and relaunches the game from the home screen when needed. |
| `LANDSCAPE_UNVERIFIED` | The game display is not 16:10 landscape. The program retries within limits; it never changes Display 0, so check MuMu's settings. |
| `EMULATOR_GRAPHICS_UNAVAILABLE` | The emulator's graphics service is gone. Restart the instance in MuMu's multi-instance manager. |
| `UNSUPPORTED_CAMP_SCENE` | The camp interface was recognised but the terrain is not calibrated (new island or game version). No touches are sent. |
| `RULES_CHANGED` | The rule file changed during a run, or its required header or footer is missing. Stop with option 4 and verify the file. If the rules were updated, choose option 1 for a new cycle instead of forcing an old checkpoint to resume. |
| OCR fails, buttons not found | Make sure Traditional Chinese Windows OCR is installed and the game is in Traditional Chinese. |
| Keeps waiting 120 s | The program detected manual input. Do not touch the emulator while it runs in the background; pause with option 3 first. |
| Antivirus stops the program | Check the antivirus event, the flagged file and its release source first. Do not disable antivirus or add a blanket exception for Python. |

When reporting a problem, share the error code and a redacted excerpt of `summary.txt`. Do not upload full state files, logs or screenshots.

## 11. Testing on another PC

1. Check the preparation items in section 1 and copy this folder to the new PC (do not copy personal data such as `patrol_data\state\`, `patrol_data\runs\` or `devices.json`).
2. Run the setup wizard and resolve all issues it reports.
3. Run `setup.ps1 --check` and confirm "全部通過" (all passed).
4. Open the game on the camp screen and choose option 9 for no-input diagnosis. Check both “營地 True” (camp detected) and the scene status: `UNSUPPORTED_CAMP_SCENE` is not a successful patrol check.
5. Choose option 1 to start in the background. The main screen should change to "運行中" (running); open D and check that the device, steps and inputs increase.
6. Try option 3 to pause and 3 again to resume, then 4 to stop; the status should change to "人工等待中", "運行中" and "已停止".
7. Watch at least one full cycle (4 laps) before running for a long time.
