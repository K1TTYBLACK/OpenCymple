import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from opencymple.outputs import vrcft_params as V
from opencymple.outputs.avatar import (FixedAvatar, OscQueryClient, find_avatar_config, params_from_oscquery,
                                         read_avatar_config)
from opencymple.outputs.osc import message, parse
from opencymple.outputs.vrchat import VRChatOutput
from opencymple.params import FIELDS

P = V.PREFIX


def fields(**kw):
    f = dict.fromkeys(FIELDS[:20], 0.0)
    f.update(kw)
    return f


def test_relevance_matches_vrcft_regex():
    assert V.name_matches(P + "v2/EyeLeftX", "v2/EyeLeftX")
    assert V.name_matches(P + "FT/v2/EyeLeftX", "v2/EyeLeftX")
    assert V.name_matches(P + "EyeSquintLeft", "EyeSquintLeft")
    assert not V.name_matches(P + "FT/v2/EyeSquintLeft", "EyeSquintLeft")    # legacy name, v2 address
    assert not V.name_matches(P + "v2/EyeLeftXY", "v2/EyeLeftX")
    assert V.binary_index(P + "FT/v2/EyeSquintLeft4", "v2/EyeSquintLeft") == 2
    assert V.binary_index(P + "FT/v2/EyeSquintLeft1", "v2/EyeSquintLeft") == 0
    assert V.binary_index(P + "FT/v2/EyeSquintLeft3", "v2/EyeSquintLeft") is None
    assert V.binary_index(P + "FT/v2/EyeSquintLeft4", "EyeSquintLeft") is None


def test_binary_steps_like_cymple():
    # 3 bits: Cymple's output steps at multiples of 1/7 (corpus1 OSC oracle)
    bits = lambda v, neg=False: tuple(V.binary_bit(v, k, 7, neg) for k in range(3))
    assert bits(0.14) == (False, False, False)
    assert bits(0.15) == (True, False, False)
    assert bits(3 / 7 + 0.01) == (True, True, False)
    assert bits(1.0) == (True, True, True)
    assert bits(-0.5) == (False, False, False)                 # no <name>Negative on the avatar
    assert bits(-0.5, neg=True) == (True, True, False)


def test_resolve_binds_avatar_addresses_and_native_only_without_eye_params():
    avatar = [(P + "FT/v2/EyeLeftX", float), (P + "FT/v2/EyeY", float), (P + "FT/v2/EyeSquintLeft1", bool),
              (P + "FT/v2/EyeSquintLeft2", bool), (P + "FT/v2/EyeSquintLeft4", bool),
              (P + "FT/v2/BrowExpressionLeftNegative", bool), (P + "FT/v2/BrowExpressionLeft1", bool),
              (P + "SomethingElse", float)]
    b = {x.address: x for x in V.resolve(avatar)}
    # gaze params present -> no native gaze; no Eye*Open/Lid params -> native lid stays (VRCFT rule)
    assert set(b) == {a for a, t in avatar if "Something" not in a} | {"/tracking/eye/EyesClosedAmount"}
    u = V.unified_from_fields(fields(EyeYaw_L=0.25, EyePitch_L=-0.5, EyePitch_R=-0.3, EyeSquintLeft=0.6))
    assert b[P + "FT/v2/EyeLeftX"].value(u) == pytest.approx(0.25)
    assert b[P + "FT/v2/EyeY"].value(u) == pytest.approx(-0.4)
    assert [b[P + "FT/v2/EyeSquintLeft%d" % k].value(u) for k in (1, 2, 4)] == [False, False, True]   # int(4.2)=4

    plain = {x.address for x in V.resolve([(P + "VRCEmote", int)])}
    assert plain == {"/tracking/eye/LeftRightPitchYaw", "/tracking/eye/EyesClosedAmount"}
    assert V.resolve(avatar, full_face_tracking=True) == []


def test_default_addresses_without_avatar_info():
    b = {x.address: x for x in V.resolve(None)}
    assert P + "v2/EyeLeftX" in b and P + "LeftEyeLid" in b
    assert all(x.type is not bool for x in b.values())          # bool twins would fight the floats
    u = V.unified_from_fields(fields(EyeYaw_L=1.0, EyePitch_L=1.0, EyeLidCloseLeft=1.0))
    pitch_l, yaw_l, pitch_r, yaw_r = b["/tracking/eye/LeftRightPitchYaw"].value(u)
    assert (pitch_l, yaw_l, pitch_r, yaw_r) == pytest.approx((-45.0, 45.0, 0.0, 0.0))
    assert b["/tracking/eye/EyesClosedAmount"].value(u) == pytest.approx(0.5)


def test_formulas_against_a_cymple_osc_sample():
    # corpus1 OSC oracle, first datagrams: brows R inner = outer = 0.5597, L = 0.0072
    u = V.unified_from_fields(fields(BrowInnerUpRight=0.5597356557846069, BrowOuterUpRight=0.5597356557846069,
                                     BrowInnerUpLeft=0.007223823107779026, BrowOuterUpLeft=0.007223823107779026))
    b = {x.address: x for x in V.resolve(None)}
    assert b[P + "v2/BrowExpression"].value(u) == pytest.approx(0.2834797501564026, abs=1e-7)
    assert b[P + "BrowsInnerUp"].value(u) == pytest.approx(0.5597356557846069, abs=1e-7)
    assert b[P + "v2/BrowUpLeft"].value(u) == pytest.approx(0.007223823573440313, abs=1e-7)
    u = V.unified_from_fields(fields(EyeLidCloseRight=0.9, EyeSquintRight=0.5, EyeWideRight=0.1))
    sq = (1 - 0.1 ** 0.15) * 0.5
    assert b[P + "RightEyeLidExpandedSqueeze"].value(u) == pytest.approx(0.1 * 0.2 + 0.1 * 0.8 - sq, abs=1e-6)
    assert b[P + "v2/EyeLidRight"].value(u) == pytest.approx(0.1 * 0.75 + 0.1 * 0.25, abs=1e-6)


def test_output_sends_changes_with_deadband_and_refresh(tmp_path):
    path = tmp_path / "avtr_x.json"
    path.write_text(json.dumps({"id": "avtr_x", "parameters": [
        {"name": "v2/EyeX", "input": {"address": P + "v2/EyeX", "type": "Float"}},
        {"name": "v2/EyeOpenLeft", "input": {"address": P + "v2/EyeOpenLeft", "type": "Float"}}]}))
    out = VRChatOutput(None, FixedAvatar(read_avatar_config(str(path))), refresh_s=5.0)
    first = dict(out.messages(fields(EyeYaw_L=0.2, EyeYaw_R=0.2), now=0.0))
    assert set(first) == {P + "v2/EyeX", P + "v2/EyeOpenLeft"}
    assert out.messages(fields(EyeYaw_L=0.2, EyeYaw_R=0.2), now=0.01) == []
    assert out.messages(fields(EyeYaw_L=0.20005, EyeYaw_R=0.20005), now=0.02) == []
    assert dict(out.messages(fields(EyeYaw_L=0.2002, EyeYaw_R=0.2002), now=0.03)) == {
        P + "v2/EyeX": (pytest.approx(0.2002),)}
    assert len(out.messages(fields(EyeYaw_L=0.2002, EyeYaw_R=0.2002), now=5.0)) == 2


def test_avatar_config_files(tmp_path):
    d = tmp_path / "usr_1" / "Avatars"
    d.mkdir(parents=True)
    (d / "avtr_a.json").write_text(json.dumps({"id": "avtr_a", "name": "A", "parameters": [
        {"name": "v2/EyeLeftX", "input": {"address": P + "v2/EyeLeftX", "type": "Float"},
         "output": {"address": P + "v2/EyeLeftX", "type": "Float"}},
        {"name": "IsLocal", "output": {"address": P + "IsLocal", "type": "Bool"}}]}), encoding="utf-8-sig")
    path = find_avatar_config("avtr_a", [str(tmp_path)])
    info = read_avatar_config(path)
    assert (info.id, info.name, info.params) == ("avtr_a", "A", [(P + "v2/EyeLeftX", float)])
    assert find_avatar_config("avtr_b", [str(tmp_path)]) is None


def test_osc_strings_round_trip():
    assert parse(message("/avatar/change", "avtr_123")) == [("/avatar/change", ["avtr_123"])]


TREE = {"FULL_PATH": "/avatar/parameters", "CONTENTS": {
    "VRCEmote": {"FULL_PATH": P + "VRCEmote", "TYPE": "i", "VALUE": [0]},
    "FT": {"FULL_PATH": P + "FT", "CONTENTS": {"v2": {"FULL_PATH": P + "FT/v2", "CONTENTS": {
        "EyeLeftX": {"FULL_PATH": P + "FT/v2/EyeLeftX", "TYPE": "f", "VALUE": [0.0]},
        "EyeSquintLeft1": {"FULL_PATH": P + "FT/v2/EyeSquintLeft1", "TYPE": "T", "VALUE": [False]}}}}}}}


def test_oscquery_tree_and_client():
    assert sorted(params_from_oscquery(TREE)) == sorted([
        (P + "VRCEmote", int), (P + "FT/v2/EyeLeftX", float), (P + "FT/v2/EyeSquintLeft1", bool)])

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = {"/avatar/change": {"FULL_PATH": "/avatar/change", "TYPE": "s", "VALUE": ["avtr_q"]},
                    "/avatar/parameters": TREE}.get(self.path)
            self.send_response(200 if body else 404)
            self.end_headers()
            if body:
                self.wfile.write(json.dumps(body).encode())

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        info = OscQueryClient("127.0.0.1", server.server_port).avatar()
    finally:
        server.shutdown()
    assert (info.id, info.full_face_tracking, info.source) == ("avtr_q", False, "oscquery")
    assert len(info.params) == 3
    assert [b.address for b in V.resolve(info.params) if b.address.startswith("/tracking/")] == [
        "/tracking/eye/EyesClosedAmount"]


def test_mouth_shapes_from_fields():
    u = V.unified_from_fields(fields(MouthSmileLeft=0.4, LipSuckUL=0.2, LipSuckDL=0.6, TongueWide=0.3,
                                     LipRaiseUR=0.5, JawFwd=0.7, MouthShrugLower=0.1))
    assert u.face_active                                    # mouth fields present
    assert u.s("MouthCornerPullLeft") == u.s("MouthCornerSlantLeft") == 0.4
    assert u.s("LipSuckCornerLeft") == pytest.approx(0.4)   # mean of upper and lower
    assert u.s("TongueFlat") == 0.3 and u.s("MouthUpperDeepenRight") == 0.5
    assert u.s("JawForward") == 0.7 and u.s("MouthRaiserLower") == 0.1
    assert not V.unified_from_fields(dict.fromkeys(FIELDS[:20], 0.0)).face_active


def test_mouth_parameters_and_cymple_legacy_lip():
    b = {x.address[len(P):]: x for x in V.resolve(None)}
    u = V.unified_from_fields(fields(JawOpen=0.5, MouthClosed=0.2, MouthSmileRight=0.1, MouthFrownRight=0.3,
                                     MouthStretchRight=0.4, TongueOut=0.6, JawLeft=0.25,
                                     MouthUpperShiftRight=0.2, MouthLowerShiftRight=0.4))
    assert b["v2/JawX"].value(u) == pytest.approx(-0.25)
    assert b["v2/MouthX"].value(u) == pytest.approx(0.3)
    assert b["v2/SmileSadRight"].value(u) == pytest.approx(0.1 - 0.4)       # smile - max(frown, stretch)
    assert b["JawOpenApe"].value(u) == pytest.approx(0.5 - 0.2)            # Cymple: SRanipal JawOpen = JawOpen
    assert b["TongueSteps"].value(u) == pytest.approx(1.0 - 0.2)           # step1 - step2
    assert b["SmileSadRight"].value(u) == pytest.approx(0.1 - 0.4)
    assert b["MouthX"].value(u) == pytest.approx(0.3)                      # averaged, not max (0.4)


def test_catalog_has_every_vrcft_v2_shape():
    names = {q.name for q in V.CATALOG}
    assert all("v2/" + n in names for n in V.UNIFIED_EXPRESSIONS)
    assert {"v2/MouthSmileLeft", "v2/MouthSadRight", "TongueSteps", "PuffOverturn", "ExpressionTrackingActive"} <= names


def test_tracking_toggles_and_fake_pupil_osc():
    b = {x.address[len(P):]: x for x in V.resolve(None)}
    f_all = dict.fromkeys(FIELDS, 0.0)
    f_all.update(EyeYaw_L=0.4, EyeLidCloseLeft=0.8, Eye_Pupil_Left=0.6, Eye_Pupil_Right=0.4, JawOpen=0.7)

    out = VRChatOutput(None, avatars=None, refresh_s=5.0)
    sent0 = dict(out.update(f_all, now=0.0))
    assert sent0[P + "v2/EyeLeftX"] == (pytest.approx(0.4),)
    assert sent0[P + "v2/JawOpen"] == (pytest.approx(0.7),)
    assert sent0[P + "v2/PupilDilation"] == (pytest.approx(0.5),)
    assert b["v2/PupilDiameterLeft"].value(V.unified_from_fields(f_all)) == pytest.approx(0.06)

    # Disable eye tracking while mouth stays active -> non-gaze eye params stay frozen, gaze twitches, JawOpen updates
    out.set_tracking(eyes=False)
    sent1 = dict(out.update({"JawOpen": 0.75}, now=0.1))
    assert P + "v2/EyeOpenLeft" not in sent1
    assert sent1[P + "v2/EyeLeftX"] == (pytest.approx(0.398),)
    assert sent1[P + "v2/JawOpen"] == (pytest.approx(0.75),)
    assert out._fields["EyeYaw_L"] == pytest.approx(0.4)

    # Disable mouth tracking too -> non-tongue mouth params stay frozen, gaze & tongue twitch each interval
    out.set_tracking(mouth=False)
    sent2 = dict(out.update({}, now=0.2))
    assert P + "v2/JawOpen" not in sent2
    assert sent2[P + "v2/EyeLeftX"] == (pytest.approx(0.402),)
    assert sent2[P + "v2/TongueLeft"] == (pytest.approx(0.004),)
    assert out._fields["JawOpen"] == pytest.approx(0.75)

    sent3 = dict(out.update({}, now=0.4))
    assert sent3[P + "v2/EyeLeftX"] == (pytest.approx(0.398),)
    assert sent3[P + "v2/TongueLeft"] == (pytest.approx(0.0),)


def test_native_face_tracking_blob_and_switching():
    from opencymple.outputs.avatar import AvatarInfo

    u = V.unified_from_fields(fields(
        EyeYaw_R=0.5, EyePitch_R=0.25,
        EyeYaw_L=0.5, EyePitch_L=-0.5,
        EyeLidCloseRight=1.0, EyeLidCloseLeft=0.2,
        Eye_Pupil_Right=0.6, Eye_Pupil_Left=0.4,
        JawOpen=1.0, MouthSmileRight=0.5, TongueOut=0.4,
    ))
    blob = V.native_face_blob(u)
    assert len(blob) == 102
    assert blob[0] == round(0.5 * 255) and blob[1] == 0          # EyeLookOutRight / EyeLookInRight
    assert blob[2] == round(0.25 * 255) and blob[3] == 0         # EyeLookUpRight / EyeLookDownRight
    assert blob[4] == 0 and blob[5] == round(0.5 * 255)          # EyeLookOutLeft / EyeLookInLeft
    assert blob[6] == 0 and blob[7] == round(0.5 * 255)          # EyeLookUpLeft / EyeLookDownLeft
    assert blob[8] == 255 and blob[9] == round(0.2 * 255)        # EyeClosedRight / EyeClosedLeft
    assert blob[10] == round(0.6 * 255)                          # PupilDilationRight
    assert blob[11] == round(0.4 * 255)                          # PupilDilationLeft
    assert blob[36] == 255                                       # JawOpen
    assert blob[70] == round(0.5 * 255)                          # MouthCornerPullRight
    assert blob[86] == round(0.4 * 255)                          # TongueOut

    class Watcher:
        version = 1
        current = AvatarInfo("avtr_ft", "FT Avatar", [(P + "VRCEmote", int)], full_face_tracking=True, source="oscquery")

    out = VRChatOutput(None, Watcher(), refresh_s=5.0, native_face_tracking=False)
    assert out.messages(fields(JawOpen=0.5), now=0.0) == []

    out.set_native_face_tracking(True)
    msgs = out.messages(fields(JawOpen=1.0), now=0.1)
    assert len(msgs) == 1 and msgs[0][0] == "/tracking/face/v1"
    assert isinstance(msgs[0][1][0], bytes) and len(msgs[0][1][0]) == 102
    assert msgs[0][1][0][36] == 255
    assert out.messages(fields(JawOpen=1.0), now=0.2) == []      # unchanged blob suppressed
    assert len(out.messages(fields(JawOpen=1.0), now=5.2)) == 1  # re-sent on refresh
    assert parse(message(*msgs[0][0:1], *msgs[0][1])) == [("/tracking/face/v1", [msgs[0][1][0]])]

    out.set_native_face_tracking(False)
    assert out.messages(fields(JawOpen=0.5), now=5.3) == []


def test_native_face_tracking_with_tracking_toggles():
    f_all = dict.fromkeys(FIELDS, 0.0)
    f_all.update(EyeYaw_L=0.5, EyeLidCloseLeft=0.8, Eye_Pupil_Left=0.4, JawOpen=0.8)

    out = VRChatOutput(None, avatars=None, refresh_s=5.0, native_face_tracking=True)
    msgs0 = out.update(f_all, now=0.0)
    assert len(msgs0) == 1 and msgs0[0][0] == "/tracking/face/v1"
    b0 = msgs0[0][1][0]
    assert b0[5] == round(0.5 * 255) and b0[9] == round(0.8 * 255)
    assert b0[11] == round(0.4 * 255) and b0[36] == round(0.8 * 255)

    out.set_tracking(eyes=False)
    msgs1 = out.update({"JawOpen": 0.6}, now=0.1)
    b1 = msgs1[0][1][0]
    assert b1[5] == round(0.498 * 255) and b1[9] == round(0.8 * 255) and b1[11] == round(0.4 * 255)
    assert b1[36] == round(0.6 * 255)

    out.set_tracking(mouth=False)
    msgs2 = out.update({}, now=0.2)
    b2 = msgs2[0][1][0]
    assert b2[5] == round(0.502 * 255) and b2[36] == round(0.6 * 255)
    assert b2[90] == 1  # TongueLeft keepalive twitch (0.004 * 255 -> 1)
    assert out.update({}, now=0.3) == []  # unchanged within the same twitch interval
    msgs4 = out.update({}, now=0.4)
    b4 = msgs4[0][1][0]
    assert b4[5] == round(0.498 * 255) and b4[90] == 0


def test_runtime_shell_and_window_native_face_tracking(tmp_path, monkeypatch):
    import argparse
    import socket
    from opencymple import models as M
    from opencymple import settings as S
    from opencymple.runtime import Runtime

    cfg = tmp_path / "cfg"
    cfg.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.setenv("OPENCYMPLE_CONFIG", str(cfg))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(run_dir))
    monkeypatch.setattr(M, "load_models", lambda *a, **kw: {})
    monkeypatch.setattr(M, "warmup", lambda *a, **kw: None)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(2.0)
    port = sock.getsockname()[1]

    opts = S.load_options()
    opts["osc"]["target"] = "127.0.0.1:%d" % port
    opts["osc"]["avatar"] = "none"
    opts["native_face_tracking"] = True
    S.save_options(opts)

    PySide6 = pytest.importorskip("PySide6")
    del PySide6
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from opencymple.ui.app import MainWindow
    from opencymple.ui.shell import Shell

    app = QApplication.instance() or QApplication([])
    del app
    rt = Runtime(S.resolve_ini(), str(tmp_path))
    args = argparse.Namespace(no_osc=False, osc_listen=0)
    shell = Shell(rt, args, S.load_options())
    win = None
    try:
        assert rt.native_face_tracking is True
        assert rt.vrchat is not None and rt.vrchat.native_face_tracking is True
        rt.vrchat.update(dict.fromkeys(FIELDS, 0.0) | {"JawOpen": 0.5}, now=1.0)
        datagram, _ = sock.recvfrom(4096)
        decoded = parse(datagram)
        assert len(decoded) == 1 and decoded[0][0] == "/tracking/face/v1"
        assert len(decoded[0][1][0]) == 102 and decoded[0][1][0][36] == round(0.5 * 255)

        win = MainWindow(rt, args, shell.opts, shell=shell)
        assert win.native_ft_toggle.isChecked() is True
        win.native_ft_toggle.setChecked(False)
        assert rt.native_face_tracking is False
        assert rt.vrchat.native_face_tracking is False
        assert S.load_options()["native_face_tracking"] is False

        win.native_ft_toggle.setChecked(True)
        assert rt.native_face_tracking is True
        assert rt.vrchat.native_face_tracking is True
        assert S.load_options()["native_face_tracking"] is True

        # Restarting OSC via _apply_osc preserves native_face_tracking
        win._apply_osc()
        assert rt.vrchat.native_face_tracking is True
    finally:
        if win is not None:
            win.close()
        shell.server.close()
        shell.tray.hide()
        rt.stop()
        sock.close()
