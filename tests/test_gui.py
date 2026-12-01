"""The window and Runtime on a replayed capture: every change reaches the pipeline and our INI,
Cymple's files stay as they were. Needs the local install, the capture and PySide6."""
import argparse
import json
import logging
import os
import shutil
import socket
import time

import pytest

pytest.importorskip("PySide6")
os.environ["QT_QPA_PLATFORM"] = "offscreen"          # never on the real desktop, whatever the session sets

from opencymple import calibration as C                       # noqa: E402
from opencymple import settings as S                          # noqa: E402
from opencymple.gaze import gaze_filter_params                # noqa: E402

HERE = os.path.dirname(__file__)
CAPTURE = os.path.join(HERE, "..", "captures", "live-test-1.cap")
INI = os.environ.get("CYMPLE_INI")                   # a calibrated Windows Cymple INI, for the install tests
MODELS = os.environ.get("CYMPLE_MODELS")
pytestmark = pytest.mark.skipif(not (INI and MODELS and os.path.exists(CAPTURE)),
                                reason="needs the Cymple install and captures/live-test-1.cap")


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """Runtime on our settings copy, imported from a copy of the real Cymple INI."""
    from opencymple.runtime import Runtime
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    shutil.copy(INI, cfg / "iniFile.ini")
    if os.path.isdir(os.path.join(os.path.dirname(INI), "avatarParaments")):
        shutil.copytree(os.path.join(os.path.dirname(INI), "avatarParaments"), cfg / "avatarParaments")
    monkeypatch.setenv("OPENCYMPLE_CONFIG", str(tmp_path / "cfg"))
    rt = Runtime(S.resolve_ini(), MODELS)
    rt.start()
    rt.start_source(replay=CAPTURE, loop=True)
    yield rt
    rt.stop()


def _pump(app, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def test_window_changes_apply_and_save(runtime):
    from PySide6.QtWidgets import QApplication
    from opencymple.ui.app import MainWindow
    app = QApplication.instance() or QApplication([])
    rt = runtime
    win = MainWindow(rt, argparse.Namespace(no_osc=True, osc_listen=0), S.load_options())
    try:
        _pump(app, 2.0)
        panel = win.eye_panels[0]
        assert panel.raw.image is not None and panel.raw.quad is not None and len(panel.crop.points) == 8
        assert win.mouth_panel.crop.image is not None
        assert "received" in panel.stats.text()

        s = win.eye_sliders["eye_gaze_filter"]
        s.slider.setValue(s.slider.maximum())                     # 1.0
        assert rt.calib.eye_gaze_filter == pytest.approx(1.0)
        assert rt.pipeline.face.gaze.filters[0].min_cutoff == pytest.approx(gaze_filter_params(1.0)[0])

        win._mouth_rect_drawn(0.2, 0.3, 0.6, 0.8)                 # drag on the mouth preview
        m = rt.calib.mouth
        assert not m.auto_roi and not win.auto_roi.isChecked()
        assert (m.upper, m.bottom, m.width, m.x_offset) == pytest.approx((0.3, 0.8, 0.4, 0.4))
        _pump(app, 0.5)
        obs = rt.pipeline.snapshot()["mouth"]
        assert obs.quad is None and obs.rect is not None

        assert not win.afk_toggle.isChecked() and not rt.pipeline.afk.enabled
        assert any(rt.pipeline.snapshot()["mouth_fields"].values())
        win.afk_toggle.setChecked(True)                           # live-test-1 was recorded with the headset off
        assert rt.pipeline.afk.enabled and S.load_options()["afk"]["enabled"]
        _pump(app, 1.5)
        snap = rt.pipeline.snapshot()
        assert rt.pipeline.afk.away and not any(snap["mouth_fields"].values()) and not any(snap["gaze"].values())
        assert not win.afk_status.isHidden()
        win.afk_toggle.setChecked(False)
        _pump(app, 0.5)
        assert not rt.pipeline.afk.away and any(rt.pipeline.snapshot()["mouth_fields"].values())
        assert win.afk_status.isHidden()

        win.amp_sliders[14].spin.setValue(2.0)                    # "Smile" -> slot 14
        assert rt.calib.amps["Amp_ShrugLowerAmp"] == 2.0 and rt.pipeline.mouth_core.slots[14] == 2.0

        rt.calib.eyes[0].roi_quad = None
        win._calibrate_roi((0, 1))
        assert rt.calib.eyes[0].roi_quad is not None and rt.pipeline.workers[0].tracker.roi_quad is not None

        out = os.path.join(os.path.dirname(rt.ini), "export.json")
        rt.flush()
        S.export_bundle(out, rt.ini)
        win.eye_sliders["eye_gaze_filter"].spin.setValue(0.3)
        win.amp_sliders[14].spin.setValue(0.5)
        rt.flush()
        S.import_bundle(out)
        rt.reload()
        win._sync_from_runtime()
        assert rt.calib.eye_gaze_filter == 1.0 and win.eye_sliders["eye_gaze_filter"].spin.value() == 1.0
        assert win.amp_sliders[14].spin.value() == 2.0 and rt.pipeline.mouth_core.slots[14] == 2.0

        rt.flush()
        ours = C.read_ini(rt.ini)
        assert ours["OSC"]["eyeGazeFilter"] == "1.000000"
        assert ours["Cymple_Mouth"]["v1_auto_roi_calibration"] == "false"
        assert ours["CympleFace_LeftEye"]["RoiQuadValid"] == "true"
        with open(os.path.join(rt.avatar_dir, "avatarParaments", "default.json")) as f:
            assert json.load(f)["OSC"]["Amp_ShrugLowerAmp"] == 2.0
    finally:
        win.close()


def test_osc_output_and_avatar_amplitudes(runtime):
    from opencymple.outputs.avatar import AvatarInfo
    rt = runtime
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(3.0)
    rt.start_osc("127.0.0.1:%d" % sock.getsockname()[1], avatar="none", listen_port=0)
    try:
        assert sock.recvfrom(65536)[0].startswith(b"#bundle")
    finally:
        rt.stop_osc()
        sock.close()

    class Watcher:                                        # stands in for AvatarWatcher
        version, current = 1, AvatarInfo("avtr_test", "Test")

        def stop(self):
            pass

    rt.watcher = Watcher()
    deadline = time.monotonic() + 3
    while rt.avatar_id != "avtr_test" and time.monotonic() < deadline:
        time.sleep(0.05)
    assert rt.avatar_id == "avtr_test" and not rt.amps_own()
    rt.create_own_amps()
    rt.set_amp(0, 3.0)
    rt.flush()
    av = os.path.join(rt.avatar_dir, "avatarParaments")
    with open(os.path.join(av, "avtr_test.json")) as f:
        assert json.load(f)["OSC"]["Amp_NoseSneerAmp"] == 3.0
    assert C.load_avatar_amps(av).get("Amp_NoseSneerAmp", 1.0) != 3.0     # default set untouched
    rt.delete_own_amps()
    assert not rt.amps_own() and rt.amp_values()[0] != 3.0
    rt.watcher = None


def test_calibration_flows_on_replay(runtime):
    from PySide6.QtWidgets import QApplication
    from opencymple import calib as K
    from opencymple.ui.calibration import MeshTargetWindow
    app = QApplication.instance() or QApplication([])
    rt = runtime
    _pump(app, 1.5)

    rep = rt.recenter(wait=True)
    assert set(rep) == {0, 1}
    assert any(isinstance(r, dict) for r in rep.values()), rep
    ours = C.read_ini(rt.ini)["OSC"]
    for eye, r in rep.items():
        if isinstance(r, dict):
            side = ("Left", "Right")[eye]
            e = rt.calib.eyes[eye]
            assert ours["%s_Eyelid_ref_center_upper_outer_y" % side] == "%.6f" % e.lid_refs[1][1][0]
            assert ours["%s_Eyepupil_x_mid" % side] == "%.6f" % e.range_yaw[1]

    rt.set_precise(False)
    assert rt.pipeline.face.gaze.precise is False and rt.pipeline.face.gaze.mesh_valid == (False, False)
    assert rt.start_coarse()
    _pump(app, 1.0)
    rt.calibrator.coarse["until"] = 0.0                  # let the packet timer end it now
    _pump(app, 0.3)
    assert rt.calibrator.coarse is None and rt.calib_status.startswith("coarse calibration finished")
    rt.set_precise(True)

    win = MeshTargetWindow(rt)
    win.show()
    for _ in K.MESH_TARGETS:
        _pump(app, 0.1)
        win._capture()
    assert win.done and rt.calibrator.mesh is None
    saved = [e for e in (0, 1) if rt.calib.eyes[e].mesh_valid]
    assert saved, rt.calib_status
    ours = C.read_ini(rt.ini)["OSC"]
    assert ours["Left_Eyegaze_mesh_layout_version"] == "4" and ours["Left_Eyegaze_feature_mode"] == "2"
    win.close()


def test_headset_flow_on_replay(runtime):
    """The overlay's steps without OpenXR: geometry from the sticks, captures from the trigger, the
    mesh saved with that geometry."""
    from PySide6.QtWidgets import QApplication
    from opencymple.ui import xr_overlay as X
    app = QApplication.instance() or QApplication([])
    rt = runtime
    _pump(app, 1.5)

    class Xr:
        def pulse(self, *_):
            pass
    x = Xr()
    h = X.HeadsetCalibration(rt)
    h.handle_input(x, (1.0, 1.0, (0.0, 0.0), (False, False)), 0.05, 0.0)

    def trigger():
        h.handle_input(x, (0.0, 0.0, (0.0, 1.0), (False, False)), 0.01, 0.0)
        h.handle_input(x, (0.0, 0.0, (0.0, 0.0), (False, False)), 0.01, 0.0)
    trigger()
    h._prep.join(10)
    h._prepared()
    assert h.state == X.CAPTURE
    for _ in range(40):
        if h.state != X.CAPTURE:
            break
        _pump(app, 0.1)
        trigger()
    assert h.state == X.DONE, h.message
    y, s = h.geometry.y, h.geometry.scale
    ours = C.read_ini(rt.ini)["OSC"]
    assert ours["eye_gaze_calibration_overlay_y_offset_meters"] == "%.6f" % y
    assert ours["eye_gaze_calibration_overlay_ring_scale"] == "%.6f" % s
    for eye, ok in h.saved.items():
        if ok:
            side = ("Left", "Right")[eye]
            assert ours["%s_Eyegaze_mesh_overlay_ring_scale" % side] == "%.6f" % s
            assert ours["%s_Eyegaze_mesh_overlay_y_offset_meters" % side] == "%.6f" % y


def test_window_decks_previews_and_log_export(runtime, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QPushButton, QToolButton
    from opencymple import logs
    from opencymple.ui import app as ui
    from opencymple.ui.app import MainWindow
    app = QApplication.instance() or QApplication([])
    win = MainWindow(runtime, argparse.Namespace(no_osc=True, osc_listen=0), S.load_options())
    try:
        _pump(app, 1.0)
        # upper deck: the pages in order, VRChat among them; lower deck: Logs and Settings
        assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == [
            "Quick", "Eyelids", "Gaze", "Mouth", "Amplitudes", "VRChat", "Logs", "Settings"]
        navs = [b.text() for b in win.findChildren(QToolButton, "nav") if not b.isHidden()]
        assert navs == ["Quick", "Eyelids", "Gaze", "Mouth", "Amplitudes", "VRChat", "Logs", "Settings"]
        # eyes show the model input only, the mouth the camera feed only
        assert win.eye_panels[0].raw.isHidden() and not win.eye_panels[0].crop.isHidden()
        assert win.mouth_panel.crop.isHidden() and not win.mouth_panel.raw.isHidden()
        # narrow window: the previews become a tab in front of VRChat
        win._place_previews(True)
        assert win.tabs.indexOf(win.previews_area) == win.tabs.indexOf(win.output_page) - 1
        win._place_previews(False)
        assert {"Import", "Export", "Export Logs"} <= {b.text() for b in win.findChildren(QPushButton)}

        logs.attach()
        try:
            logging.getLogger("test_gui").warning("hello from the window test")
            win._refresh_slow(win.rt.pipeline.snapshot())
            assert "hello from the window test" in win.log_view.toPlainText()

            out = tmp_path / "exported.log"

            class SaveDialog:
                @staticmethod
                def getSaveFileName(*_args, **_kwargs):
                    return str(out), ""
            monkeypatch.setattr(ui, "QFileDialog", SaveDialog)
            win._export_logs()
            assert "hello from the window test" in out.read_text(encoding="utf-8")
        finally:
            logging.getLogger().removeHandler(logs.BUFFER)
    finally:
        win.close()


def test_new_controls_and_recenter_overlay(runtime, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from opencymple.ui import xr_overlay as X
    from opencymple.ui.app import MainWindow
    app = QApplication.instance() or QApplication([])
    rt = runtime
    win = MainWindow(rt, argparse.Namespace(no_osc=True, osc_listen=0), S.load_options())
    try:
        _pump(app, 1.5)
        # live-test-1 has dark headset-off frames -> Pupils not found notice is shown on eye crops
        assert win.eye_panels[0].crop.notice == "Pupils not found"

        # Exclusive squint compensation mode selector hides the offset slider in eyelids mode
        idx_eyelids = win.squint_mode.findData("eyelids")
        win.squint_mode.setCurrentIndex(idx_eyelids)
        assert rt.calib.eye_squint_comp_mode == "eyelids"
        assert win.eye_sliders["eye_squint_gaze_compensation"].isHidden()
        rt.flush()
        assert C.read_ini(rt.ini)["OSC"]["eyeSquintCompensationMode"] == "eyelids"
        win.squint_mode.setCurrentIndex(win.squint_mode.findData("offset"))
        assert not win.eye_sliders["eye_squint_gaze_compensation"].isHidden()

        # Fake Eye_Pupil toggle activates Eye_Pupil bars in Values and writes non-zero values
        assert "Eye_Pupil_Left" in win.bars.inactive
        win.fake_pupil_toggle.setChecked(True)
        assert "Eye_Pupil_Left" not in win.bars.inactive
        assert rt.pipeline.face.fake_pupil and S.load_options()["fake_pupil"]["enabled"]
        _pump(app, 0.2)
        assert rt.pipeline.snapshot()["gaze"]["Eye_Pupil_Left"] > 0.0

        # Individual eye/mouth tracking toggles
        win.eye_tracking_toggle.setChecked(False)
        assert not win.recenter_button.isEnabled()
        _pump(app, 0.35)
        assert not rt.pipeline.eye_enabled and win.eye_panels[0].stats.text() == "eye tracking disabled"
        assert rt.pipeline.snapshot()["gaze"] is not None and rt.pipeline.snapshot()["mouth_fields"] is not None
        win.mouth_tracking_toggle.setChecked(False)
        _pump(app, 0.35)
        assert not rt.pipeline.mouth_enabled and win.mouth_panel.stats.text() == "mouth tracking disabled"
        assert rt.pipeline.snapshot()["mouth_fields"] is not None
        win.eye_tracking_toggle.setChecked(True)
        win.mouth_tracking_toggle.setChecked(True)
        assert win.recenter_button.isEnabled()

        # Native Face Tracking toggle updates runtime and saves options
        assert not win.native_ft_toggle.isChecked() and not rt.native_face_tracking
        win.native_ft_toggle.setChecked(True)
        assert rt.native_face_tracking and S.load_options()["native_face_tracking"] is True
        win.native_ft_toggle.setChecked(False)
        assert not rt.native_face_tracking and S.load_options()["native_face_tracking"] is False

        # Full eyelid sync toggle is hidden until Sync eyelids (switch 9) is enabled
        assert win.full_lid_sync_row.isHidden()
        win.eye_switches[9].setChecked(True)
        assert not win.full_lid_sync_row.isHidden()
        win.full_lid_sync_toggle.setChecked(True)
        assert rt.calib.full_lid_sync is True
        rt.flush()
        assert C.read_ini(rt.ini)["OSC"]["fullLidSync"] == "true"
        assert C.load(rt.ini).full_lid_sync is True
        win.eye_switches[9].setChecked(False)
        assert win.full_lid_sync_row.isHidden()

        # Recenter button spawns OpenXR recenter overlay mode
        started = []
        monkeypatch.setattr(win.headset, "start", lambda mode="precise": started.append(mode) or None)
        win.recenter_button.click()
        assert started == ["recenter"]
    finally:
        win.close()
