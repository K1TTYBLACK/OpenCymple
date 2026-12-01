"""OpenCymple as an app: desktop entry, single-instance commands, tray shell, background start.
The shell and background tests need the local install, the capture and PySide6; they never send
OSC (the user's VRChat may be running) and use their own socket and config directories."""
import argparse
import os
import shutil
import subprocess
import sys
import threading
import time

import pytest

from opencymple import calibration as C
from opencymple import desktop, instance
from opencymple import opencymple as O

HERE = os.path.dirname(__file__)
CAPTURE = os.path.join(HERE, "..", "captures", "live-test-1.cap")
INI = os.environ.get("CYMPLE_INI")                   # a calibrated Windows Cymple INI, for the install tests
MODELS = os.environ.get("CYMPLE_MODELS")
needs_install = pytest.mark.skipif(not (INI and MODELS and os.path.exists(CAPTURE)),
                                   reason="needs the Cymple install and captures/live-test-1.cap")


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    for var in ("XDG_RUNTIME_DIR", "XDG_DATA_HOME", "XDG_STATE_HOME"):
        (tmp_path / var).mkdir()
        monkeypatch.setenv(var, str(tmp_path / var))
    monkeypatch.setenv("OPENCYMPLE_CONFIG", str(tmp_path / "cfg"))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return tmp_path


def test_install_and_uninstall(dirs, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(dirs / "home"))            # ~/.local/bin for the command link
    assert O.main(["install"]) == 0
    entry, icon = desktop.entry_path(), desktop.installed_icon_path()
    assert entry.startswith(str(dirs / "XDG_DATA_HOME")) and os.path.isfile(icon)
    text = open(entry).read()
    assert "Name=OpenCymple" in text and "Categories=Utility;X-WiVRn-VR;" in text
    assert "Icon=opencymple" in text and "Exec=%s" % desktop.executable()[0] in text
    assert "[Desktop Action calibrate]" in text and "calibrate precise" in text
    if shutil.which("desktop-file-validate"):
        r = subprocess.run(["desktop-file-validate", entry], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    link = desktop.link_path()
    assert link.startswith(str(dirs / "home")) and os.path.realpath(link) == os.path.realpath(desktop.executable()[0])
    assert O.main(["install"]) == 0                                       # again: link replaced, no error
    assert O.main(["uninstall"]) == 0
    assert not os.path.exists(entry) and not os.path.exists(icon) and not os.path.lexists(link)
    os.makedirs(os.path.dirname(link), exist_ok=True)
    open(link, "w").close()                                               # someone else's file stays
    O.main(["install"])
    assert not os.path.islink(link)
    O.main(["uninstall"])
    assert os.path.isfile(link)


def test_desktop_file_name(dirs):
    assert desktop.desktop_file_name() == "opencymple"
    apps = dirs / "XDG_DATA_HOME" / "applications"
    apps.mkdir(parents=True, exist_ok=True)
    (apps / "opencymple-0.2.0-x86_64.desktop").write_text("[Desktop Entry]\nName=OpenCymple\n")
    assert desktop.desktop_file_name() == "opencymple-0.2.0-x86_64"
    (apps / "opencymple.desktop").write_text("[Desktop Entry]\nName=OpenCymple\n")
    assert desktop.desktop_file_name() == "opencymple"


def test_exec_quoting():
    assert desktop._quote("/usr/bin/opencymple") == "/usr/bin/opencymple"
    assert desktop._quote("/opt/my apps/opencymple") == '"/opt/my apps/opencymple"'
    assert desktop._quote('a"b$c') == '"a\\"b\\$c"'


def test_commands_without_an_app(dirs, capsys):
    assert O.main(["status"]) == 1 and O.main(["quit"]) == 1
    assert "not running" in capsys.readouterr().out
    assert instance.send({"cmd": "ping"}) is None


def test_tracking_cli_and_shell_commands(dirs, monkeypatch, capsys):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from opencymple import models as M
    from opencymple import settings as S
    from opencymple.runtime import Runtime
    from opencymple.ui import shell as SH

    monkeypatch.setattr(M, "load_models", lambda *a, **kw: {})
    monkeypatch.setattr(M, "warmup", lambda *a, **kw: None)
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: None))
    app = QApplication.instance() or QApplication([])
    cfg = dirs / "cfg"
    cfg.mkdir()
    rt = Runtime(S.resolve_ini(), str(cfg))
    rt.start()
    args = argparse.Namespace(no_osc=True, osc_listen=0, headless=True)
    class FakeSound:
        def __init__(self):
            self.played = []
            self.closed = False
        def play(self, name):
            self.played.append(name)
        def close(self):
            self.closed = True
    sfx = FakeSound()
    shell = SH.Shell(rt, args, S.load_options(), sound=sfx)
    def run_cli(*argv):
        res = {}
        t = threading.Thread(target=lambda: res.update(rc=O.main(list(argv))))
        t.start()
        _pump(app, 5.0, until=lambda: not t.is_alive())
        t.join(1)
        return res["rc"], capsys.readouterr().out

    try:
        rc, out = run_cli("tracking", "eye", "disable")
        assert rc == 0 and "eye tracking disabled" in out
        assert not rt.pipeline.eye_enabled and S.load_options()["tracking"]["eyes"] is False

        rc, out = run_cli("tracking", "eye", "toggle")
        assert rc == 0 and "eye tracking enabled" in out
        assert rt.pipeline.eye_enabled and S.load_options()["tracking"]["eyes"] is True

        rc, out = run_cli("tracking", "mouth", "disable")
        assert rc == 0 and "mouth tracking disabled" in out
        assert not rt.pipeline.mouth_enabled and S.load_options()["tracking"]["mouth"] is False

        rc, out = run_cli("tracking", "mouth", "enable")
        assert rc == 0 and "mouth tracking enabled" in out
        assert rt.pipeline.mouth_enabled and S.load_options()["tracking"]["mouth"] is True

        rc, out = run_cli("tracking", "both", "toggle")
        assert rc == 0 and "eye disabled" in out and "mouth disabled" in out
        assert not rt.pipeline.eye_enabled and not rt.pipeline.mouth_enabled

        # Open window syncs its toggles when CLI commands run
        assert _ask(app, {"cmd": "show"})["ok"] and shell.window is not None
        assert not shell.window.eye_tracking_toggle.isChecked()
        assert not shell.window.mouth_tracking_toggle.isChecked()
        rc, out = run_cli("tracking", "eye", "enable")
        assert rc == 0 and shell.window.eye_tracking_toggle.isChecked()
        assert rt.pipeline.eye_enabled
        assert sfx.played == ["error", "done", "error", "done", "error", "done"]

        # `recenter` and `calibrate precise` CLI commands launch the headset overlay in the matching mode
        started = []
        monkeypatch.setattr(shell.headset, "start", lambda mode="precise": started.append(mode) and None)
        rc, out = run_cli("recenter")
        assert rc == 0 and "headset recentering started" in out
        rc, out = run_cli("calibrate", "precise")
        assert rc == 0 and "headset calibration started" in out
        assert started == ["recenter", "precise"]

        monkeypatch.setattr(shell.headset, "start", lambda mode="precise": "eye tracking is disabled")
        rc, out = run_cli("recenter")
        assert rc == 1 and "eye tracking is disabled" in out
        assert sfx.played[-1] == "error"
    finally:
        if not shell.quitting:
            shell.quit()
    assert sfx.closed


# ---- the shell in this process -----------------------------------------------------------
def _pump(app, seconds, until=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not (until and until()):
        app.processEvents()
        time.sleep(0.01)


def _ask(app, request, timeout=10.0):
    """Send from a thread while the GUI thread pumps events (the shell answers there)."""
    out = {}
    t = threading.Thread(target=lambda: out.update(reply=instance.send(request, timeout=timeout)))
    t.start()
    _pump(app, timeout, until=lambda: not t.is_alive())
    t.join(1)
    return out.get("reply")


@needs_install
def test_shell_commands(dirs, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from opencymple import settings as S
    from opencymple.runtime import Runtime
    from opencymple.ui import shell as SH
    from opencymple.ui import xr_overlay
    app = QApplication.instance() or QApplication([])
    cfg = dirs / "cfg"
    cfg.mkdir()
    shutil.copy(INI, cfg / "iniFile.ini")
    if os.path.isdir(os.path.join(os.path.dirname(INI), "avatarParaments")):
        shutil.copytree(os.path.join(os.path.dirname(INI), "avatarParaments"), cfg / "avatarParaments")
    monkeypatch.setattr(xr_overlay, "available", lambda: "no headset in tests")
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: None))
    rt = Runtime(S.resolve_ini(), MODELS)
    rt.start()
    rt.start_source(replay=CAPTURE, loop=True)
    args = argparse.Namespace(no_osc=True, osc_listen=0, headless=True)
    shell = SH.Shell(rt, args, S.load_options())
    try:
        assert rt.vrchat is None and shell.window is None
        assert _ask(app, {"cmd": "ping"})["ok"]
        _pump(app, 1.5)
        st = _ask(app, {"cmd": "status"})
        assert st["ok"] and len(st["eyes"]) == 2 and any(st["eyes"]), st
        rep = _ask(app, {"cmd": "calibrate", "mode": "precise"})
        assert not rep["ok"] and "no headset in tests" in rep["message"]
        rep = _ask(app, {"cmd": "recenter"})
        assert not rep["ok"] and "no headset in tests" in rep["message"]
        rep = _ask(app, {"cmd": "calibrate", "mode": "coarse"})
        assert rep["ok"] and rt.calibrator.coarse is not None and not rt.calib.precise_gaze
        rt.stop_coarse()
        rt.set_precise(True)
        assert _ask(app, {"cmd": "show"})["ok"] and shell.window is not None
        win = shell.window
        _pump(app, 0.5)
        win.close()
        _pump(app, 0.2)
        assert shell.window is None and rt.pipeline is not None
        assert not _ask(app, {"cmd": "nonsense"})["ok"]
        assert _ask(app, {"cmd": "quit"})["ok"]
        _pump(app, 0.5, until=lambda: shell.quitting)
        assert shell.quitting
    finally:
        if not shell.quitting:
            shell.quit()


@needs_install
def test_command_starts_a_background_app(dirs):
    """`opencymple tracking ...` with nothing running: a headless app starts, runs the command and stays."""
    pytest.importorskip("PySide6")
    py = [sys.executable, "-m", "opencymple.opencymple"]
    env = dict(os.environ)
    try:
        r = subprocess.run(py + ["--no-osc", "--replay", CAPTURE, "--loop", "tracking", "eye", "toggle"], env=env,
                           capture_output=True, text=True, timeout=90)
        assert "starting OpenCymple in the background" in r.stdout, r.stdout + r.stderr
        assert r.stdout.splitlines()[-1] == "eye tracking disabled", r.stdout + r.stderr
        r = subprocess.run(py + ["status"], env=env, capture_output=True, text=True, timeout=20)
        assert r.returncode == 0, r.stdout
    finally:
        r = subprocess.run(py + ["quit"], env=env, capture_output=True, text=True, timeout=20)
    assert r.returncode == 0 and "stopped" in r.stdout
    deadline = time.monotonic() + 15
    while instance.running() and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not instance.running()
