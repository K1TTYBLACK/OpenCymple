<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="design/logo/opencymple-readme-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="design/logo/opencymple-readme-light.svg" />
    <img src="design/logo/opencymple-readme-light.svg" alt="OpenCymple" height="72" />
  </picture>

  <p>Native Linux runtime for <strong><a href="https://github.com/Dominocs/Project_Cymple">Project Cymple</a></strong> eye and face trackers.</p>
</div>

OpenCymple receives your tracker's camera streams, runs Cymple's neural network models locally on Linux, and sends eye and mouth tracking directly to VRChat over OSC—no Windows app, Wine, or SteamVR needed.

Discord server: https://discord.gg/t5fUd2eQCH

## Features

- **Full eye & mouth tracking** — Gaze, blinking, squint, eye widen, brows, jaw, lips, cheeks, and tongue.
- **Direct VRChat OSC output** — Sends VRCFaceTracking-compatible parameters, VRChat native eye tracking, and native face tracking, with automatic avatar detection via OSCQuery or your Proton config.
- **In-headset calibration** — 13-point gaze calibration overlay rendered directly inside your headset via OpenXR (works with WiVRn), plus quick recentering.
- **WiVRn integration** — Optionally register OpenCymple in your desktop menu and WiVRn's application list.
- **CLI available** — Bind WayVR watch buttons or hotkeys to calibrate, recenter, toggle tracking, etc.

<table>
  <tr>
    <td align="center" width="33%"><img src="docs/screenshots/quick.png" alt="OpenCymple Quick tab" /><br /><sub><strong>Quick</strong> — toggles, calibration &amp; live values</sub></td>
    <td align="center" width="33%"><img src="docs/screenshots/gaze.png" alt="OpenCymple Gaze tab" /><br /><sub><strong>Gaze</strong> — smoothing, squint comp &amp; ROI</sub></td>
    <td align="center" width="33%"><img src="docs/screenshots/amplitudes.png" alt="OpenCymple Amplitudes tab" /><br /><sub><strong>Amplitudes</strong> — per-expression tuning</sub></td>
  </tr>
</table>

## Quick Start

### Option 1: Install the latest AppImage from Releases

Download the latest AppImage from [Releases](https://github.com/K1TTYBLACK/OpenCymple/releases), then install it using one of the following methods:

- **With an AppImage manager (recommended):** Install it using **[Shelly](https://www.seafoam-labs.org/shelly-alpm/)** or **[GearLever](https://flathub.org/en/apps/it.mijorus.gearlever)**.
- **Manually:** Make it executable and run it from the terminal:
  ```bash
  chmod +x OpenCymple-*.AppImage
  ./OpenCymple-*.AppImage
  ```
  *(Optional)* Run `./OpenCymple-*.AppImage install` to add the desktop entry, icon (for your app menu and WiVRn), and `~/.local/bin/opencymple` link.

### Option 2: Build the AppImage yourself

If you have `uv` and `appimagetool` installed, build the AppImage with [`packaging/build-appimage.sh`](packaging/build-appimage.sh):

```bash
./packaging/build-appimage.sh
```

The built AppImage is saved in `packaging/`.

## CLI commands (useful for WayVR integration)

| Command | Description |
|---|---|
| `opencymple` | Open the desktop window and tray icon (or bring the existing window to front) |
| `opencymple --headless` | Start in the background with only the system tray icon |
| `opencymple calibrate precise` | Launch the 13-point gaze calibration overlay in your headset |
| `opencymple recenter` | Recenter both eyes (look straight ahead with relaxed eyes) |
| `opencymple tracking eye <enable\|disable\|toggle>` | Enable, disable, or toggle eye tracking |
| `opencymple tracking mouth <enable\|disable\|toggle>` | Enable, disable, or toggle mouth tracking |
| `opencymple tracking both <enable\|disable\|toggle>` | Enable, disable, or toggle both eye and mouth tracking |
| `opencymple status` | Check if OpenCymple is running |
| `opencymple quit` | Stop the running OpenCymple instance |
| `opencymple install` / `uninstall` | Add or remove the desktop entry, icon, and `~/.local/bin/opencymple` link |

## Configuration & Files

- **Config directory:** `~/.config/opencymple/` (override with `OPENCYMPLE_CONFIG`)
  - `opencymple.json` — App options (OSC target, AFK detection, window settings)
  - `iniFile.ini` — Calibration and tuning parameters (Cymple-compatible format)
  - `avatarParaments/` — Per-avatar amplitude overrides
- **Logs:** `~/.local/state/opencymple/opencymple.log`

Settings can be backed up or moved between machines from the **Settings** tab using **Export** / **Import**.
