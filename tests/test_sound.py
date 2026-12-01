import os
import wave

from opencymple.ui import sound as S


class _DummyProc:
    def __init__(self, rc=0):
        self.rc = rc
        self.polled = 0

    def poll(self):
        self.polled += 1
        return self.rc


def test_sound_effects_disabled_creates_no_files():
    sfx = S.SoundEffects(enabled=False)
    try:
        assert sfx.player is None
        assert sfx.files == {}
        sfx.play("trigger")
        sfx.play("unknown")
    finally:
        sfx.close()


def test_sound_effects_generates_valid_wavs_and_plays(monkeypatch):
    played = []
    monkeypatch.setattr(S.shutil, "which", lambda cmd: "/usr/bin/pw-play" if cmd == "pw-play" else None)

    def fake_popen(cmd, **_kw):
        played.append(cmd)
        return _DummyProc()

    monkeypatch.setattr(S.subprocess, "Popen", fake_popen)

    sfx = S.SoundEffects(enabled=True)
    temp_dir = sfx._dir
    try:
        assert sfx.player == "/usr/bin/pw-play"
        assert temp_dir and os.path.isdir(temp_dir)
        assert set(sfx.files) == set(S.CUES)
        for name, path in sfx.files.items():
            with wave.open(path, "rb") as w:
                assert w.getnchannels() == 1
                assert w.getsampwidth() == 2
                assert w.getframerate() == S.SAMPLE_RATE
                assert w.getnframes() > 0

        sfx.play("trigger")
        sfx.play("capture")
        sfx.play("done")
        sfx.play("error")
        sfx.play("nonexistent")
        assert played == [
            ["/usr/bin/pw-play", sfx.files["trigger"]],
            ["/usr/bin/pw-play", sfx.files["capture"]],
            ["/usr/bin/pw-play", sfx.files["done"]],
            ["/usr/bin/pw-play", sfx.files["error"]],
        ]
    finally:
        sfx.close()
    assert not os.path.exists(temp_dir)
    assert sfx.files == {} and sfx.player is None


def test_sound_effects_handles_missing_player_and_popen_error(monkeypatch):
    monkeypatch.setattr(S.shutil, "which", lambda _cmd: None)
    sfx = S.SoundEffects(enabled=True)
    assert sfx.player is None and sfx.files == {}
    sfx.play("trigger")
    sfx.close()

    monkeypatch.setattr(S.shutil, "which", lambda cmd: "/usr/bin/paplay" if cmd == "paplay" else None)

    def broken_popen(*_a, **_kw):
        raise OSError("audio daemon unavailable")

    monkeypatch.setattr(S.subprocess, "Popen", broken_popen)
    sfx2 = S.SoundEffects(enabled=True)
    try:
        sfx2.play("done")
    finally:
        sfx2.close()


def test_mesh_target_window_plays_sound_cues(monkeypatch):
    import pytest
    pytest.importorskip("PySide6")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from opencymple.calib import MESH_TARGETS
    from opencymple.ui.calibration import MeshTargetWindow

    app = QApplication.instance() or QApplication([])
    _ = app

    class FakeRuntime:
        def __init__(self):
            self.calibrator = type("C", (), {"mesh": None})()
            self.step = 0
            self.skipped_once = False

        def start_mesh(self):
            self.calibrator.mesh = type("M", (), {"step": 0, "raw": [[None] * 13, [None] * 13]})()

        def capture_mesh_point(self):
            if self.step == 1 and not self.skipped_once:
                self.skipped_once = True
                return {"point": 1, "skipped": "eyes closed"}
            k = self.step
            self.calibrator.mesh.raw[0][k] = self.calibrator.mesh.raw[1][k] = (0.0, 0.0)
            self.step += 1
            self.calibrator.mesh.step = self.step
            done = self.step == len(MESH_TARGETS)
            return {"point": k, "done": done, "saved": {0: True, 1: True} if done else {}}

        def cancel_mesh(self):
            self.calibrator.mesh = None

    class FakeSound:
        def __init__(self):
            self.played = []
            self.closed = False

        def play(self, name):
            self.played.append(name)

        def close(self):
            self.closed = True

    sfx = FakeSound()
    win = MeshTargetWindow(FakeRuntime(), sound=sfx)
    for _ in range(len(MESH_TARGETS) + 1):
        win._capture()
    win.close()
    assert sfx.played == ["capture", "error"] + ["capture"] * (len(MESH_TARGETS) - 2) + ["done"]
    assert sfx.closed

