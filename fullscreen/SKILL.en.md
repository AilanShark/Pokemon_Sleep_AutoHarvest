---
name: pokemon-sleep-autoharvest-fullscreen-en
description: Operate and maintain the Pokémon Sleep AutoHarvest FullScreen landscape edition (Windows, MuMu emulator, ADB). Use it when the user asks to install, set up, start, pause, stop, check the status of, diagnose or troubleshoot this program. The program patrols and harvests by itself; the agent only configures, starts, stops and checks it, and never taps the game step by step.
---

# Pokémon Sleep AutoHarvest FullScreen edition: notes for agents

[繁體中文](SKILL.md)

This folder holds an automation program that runs on its own for long periods. No AI is needed while it runs: patrol, recognition, taps, verification, sales, Research with friends and error recovery are all done by the program. An agent (AI or other automation) helps the user install, configure, start, stop, check the status and troubleshoot.

> Unofficial tool. Make sure the user understands that automation may violate the game's terms of service.

## 1. When to use

- The user says "install", "set up", "start patrolling", "pause", "stop", "what is the status", "why did it stop", "show me the log" and similar, about the program in this folder.
- Not for cooking, team changes, daily gifts or sleep features (the program has none of these, see section 7).

## 2. Check first

1. Windows 10/11 with Windows PowerShell 5.1 and Python 3.12 (`py -3.12 --version`).
2. The emulator is MuMu with Root and ADB enabled; the game uses the Traditional Chinese interface.
3. No other automation program controls the same emulator on this PC. List the Python controllers (read-only):

   ```powershell
   Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'sleep_(cmd|supervisor)\.py' } | Select-Object ProcessId, CommandLine
   ```

   A process whose command line is outside this folder belongs to another installation. Do not stop or disturb it, and do not start this program to control the same emulator.
4. The first-run setup is complete: `patrol_data\config\setup_complete.json`, `devices.json` and `patrol_data\state\runtime.json` exist. Otherwise do section 3 first.

## 3. First-run setup

Run in this folder (interactive; the user answers the questions):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

- The wizard lists the devices and asks for a number. The user must choose the device; an agent must not guess one on their behalf.
- Check only, without writing: `setup.ps1 --check`. Exit code 0 means everything passed; 1 means there are open problems (listed in the output).
- Setup reads the MuMu instance you select and writes this folder's configuration and initial state. It can connect an unconnected ADB port with your approval. It does not launch or touch the game. `--check` only checks the environment and existing setup.

## 4. Start, pause and stop

| Action | Command (run in this folder) |
|---|---|
| Open the console (interactive) | `powershell -NoProfile -ExecutionPolicy Bypass -File .\控制台.ps1` |
| Start a new cycle in the background | Console option 1 |
| Continue the last cycle in the background | Console option 2, or `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_background.ps1 -ExtraArgs --resume` |
| Pause / resume | Console option 3, or `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\control_background.ps1 -Action pause` |
| Stop normally | Console option 4, or `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\control_background.ps1 -Action stop` |
| Foreground run | `powershell -NoProfile -ExecutionPolicy Bypass -File .\start.ps1` (P pauses, Q stops) |
| No-input diagnosis | No-input diagnosis: connects, runs startup checks and captures a frame without tapping or dragging the game. Startup checks can still initialize the game display or Android compatibility settings. Use only while patrol is stopped. |

Rules:

- Ask the user to open the game and stay on the camp screen before starting.
- Only the user decides whether to lift a PAUSE they created or a P pause; an agent must not lift it.
- Do not delete a STOP the user created; console option 1 archives the current STOP through the existing mechanism before starting.
- Do not end processes with `Stop-Process`; always stop normally with STOP so a sale or research visit is not cut off.
- While the program runs, do not edit `AGENTS.md` (it triggers a RULES_CHANGED stop) and do not operate the emulator by hand (it is treated as manual input and waits 120 seconds).

## 5. Checking the status (read-only)

| File | Purpose |
|---|---|
| `patrol_data\state\supervisor_heartbeat.json` | `state` (starting, running, manual_wait, external_wait, user_paused, auto_wait, reset_requested, abnormal_paused, safety_stop, rule_stop, stopped, finite_end), `reason`, `steps`, `inputs`, `updated_at`, `pid`, `program`, `code` |
| `patrol_data\state\supervisor.json` | Supervisor job, consecutive Resets, current child PID, version and fingerprint |
| `patrol_data\state\runtime.json` | Cycle progress, sale journal (`accounts.<account>.bag_events`), research schedule (`social_schedule`) |
| `patrol_data\state\background_console.log` | Console output of the background run |
| `patrol_data\runs\<date>\` | `summary.txt`, events and screenshots of each run segment |

- Read the JSON files with shared access (do not lock them); the program keeps replacing them atomically.
- Console option D opens a separate details window with the same information.
- Heartbeat `state` to console status: running→運行中 (running); starting→啟動中 (starting); manual_wait, external_wait→保護等待中 (protection wait); auto_wait, reset_requested→自動復原中 (auto recovery); user_paused→人工等待中 (manual pause); abnormal_paused, safety_stop, rule_stop→錯誤中 (error), or 裝置離線 (device offline) when the reason is a device connection problem; stopped, finite_end or no process→已停止 (stopped).

## 6. Troubleshooting order

1. Read the heartbeat `state` and `reason`, then the last lines of the latest `summary.txt`.
2. Use the error table in `docs\USER_GUIDE.en.md` section 10. Common ones: `MUMU_PORT_NOT_READY` (emulator not running), `DEVICE_MISMATCH` (wrong instance; run setup again), `Runtime absent; use init` (run setup.ps1 again), `LANDSCAPE_UNVERIFIED` (game display is not 16:10 landscape).
3. The supervisor uses a 30-second cooldown for ordinary program errors or hangs, a fixed 120-second no-input wait for suspected manual input, and 60/120/180-second backoff for safety or fingerprint rechecks. Individual stages still have retry limits. User pauses and stops are not overridden.
4. To change the code, stop the program first, follow the development rules in `AGENTS.md` section 10, and run the offline tests (`docs\USER_GUIDE.en.md` section 9).

## 7. What the program does and does not do

| Feature | Status | Notes |
|---|---|---|
| Vertical camp patrol | Implemented | Centre → top → centre → bottom → centre; four verified laps per cycle. Zoom is calibrated for the current camp. |
| Camp harvest | Implemented | Identifies which helper owns a bubble and taps the helper rather than the bubble itself. After a help it collects with two horizontal rows of verified taps, then checks fresh frames for leftover drops. After a main skill moves the view, it waits and repositions first. Candy bubbles do not trigger the two rows. It defers obscured or uncertain targets rather than tapping blindly. |
| Selling ingredients when the bag is full | Implemented | Sells only when a full or over-capacity bag blocks pickup, or a clear prompt says the bag blocked a main skill. Reads capacity as X/Y rather than assuming 800. Each sale is 11 units, excludes Slowpoke Tail, and checks quantity and the difference in holdings. Unclear transactions are reconciled rather than resent. |
| Research with friends | Implemented | Due daily at 00, 04, 08, 12, 16 and 20 Taiwan time. Processes the latest due slot when safe, collects existing rewards, and does not manage friends or claim a recorded receipt twice. It can close a verified list of Ingredient Ticket S rewards already received; it never spends a ticket. |
| Error dialogs, recovery and supervisor restart | Implemented | See `AGENTS.md` section 8. |
| Automatic cooking (three meals, custom recipes, extra ingredients) | Not implemented | Possible future work; the user cooks by hand for now. |
| Automatic team building / team changes | Not implemented | Possible future work. |
| Daily gift (including free items) | Not implemented | Possible future work. |
| Waking an agent on an OS or agent-platform schedule | Not implemented | The program runs continuously in the background with its own time-slot schedule; no Windows Task Scheduler or agent schedule is needed. |
| Portrait 1080×1920 or other emulators | Not supported | This edition supports only MuMu's 16:10 landscape game display. |

## 8. Never

- Choose a device for the user, or switch to another emulator or a phone.
- Change MuMu's own settings, Display 0, the device time zone, Windows power or antivirus settings.
- Clear the journal or schedule records in `patrol_data\state\` (this could cause duplicate sales or duplicate claims).
- Upload or share `devices.json`, `user_settings.json`, `patrol_data\state\`, `patrol_data\runs\`, screenshots or logs.
- Claim the program is official.
