import math

import pytest

from opencymple import face as F
from opencymple.calibration import Calibration


def test_lid_map_endpoints():
    assert F.lid_map(0.16195, 0.16195, 0.0425) == 0.0
    assert F.lid_map(0.0425, 0.16195, 0.0425) == 1.0
    assert abs(F.lid_map(0.5 * (0.16195 + 0.0425), 0.16195, 0.0425) - 0.5) < 1e-9
    assert F.lid_map(float("nan"), 0.16, 0.04) == 0.0


def test_column_close_and_median():
    # amp 0.21: closed = 0.21 * ref, open = 0.8 * ref
    assert F.column_close(0.16, 0.2, 0.21) == pytest.approx(0.0, abs=1e-9)
    assert abs(F.column_close(0.042, 0.2, 0.21) - 1.0) < 1e-9
    assert F.column_close(0.1, 0.0, 0.21) == 0.0
    lids = (0.40, 0.42, 0.60, 0.50)          # outer open, inner nearly closed
    refs = (0.40, 0.40, 0.60, 0.60)
    vals = sorted([F.column_close(0.20, 0.20, 0.21), F.column_close(0.14, 0.20, 0.21),
                   F.column_close(0.08, 0.20, 0.21)])
    assert F.lid_close_vs_ref(lids, refs, 0.21) == pytest.approx(vals[1])
    assert vals[1] == pytest.approx(1 - (0.14 - 0.042) / (0.16 - 0.042))


def test_blend_close():
    assert F.blend_close(0.2, 1.0, 0.0) == pytest.approx(0.2)
    assert F.blend_close(0.2, 1.2, 0.1) == pytest.approx(0.14)
    assert F.blend_close(1.0, 0.5, 0.2) == pytest.approx(1.0)


def test_blink_state_machine():
    core = F.EyeCore(Calibration())
    assert core._blink(0, 0.0) == 0.0                     # first sample passes through
    assert core._blink(0, 1.0) == pytest.approx(0.98)     # closing: gain clamp(0.78+0.17+0.03)
    assert core._blink(0, 0.0) == pytest.approx(0.98 - 0.6528 * 0.98)
    for _ in range(30):
        s = core._blink(0, 0.0)
    assert s == 0.0                                       # snaps to 0 below 0.03


def test_couple_lids():
    assert F.couple_lids(1.0, 0.0, 1.0) == (1.0, 0.0)     # clear wink stays a wink
    hi, lo = F.couple_lids(0.5, 0.4, 1.0)
    assert hi == 0.5 and lo == pytest.approx(0.4 + 0.1 * 0.47)
    assert F.couple_lids(0.4, 0.5, 1.0) == pytest.approx((0.4 + 0.1 * 0.47, 0.5))


def test_full_lid_sync_follows_strongest_lid():
    cal = Calibration(switches={9: True}, full_lid_sync=True)
    core = F.EyeCore(cal)
    core.lid = [0.9, 0.1]
    f = core._fill({"EyePitch_L": 0.0, "EyePitch_R": 0.0, "EyeYaw_L": 0.0, "EyeYaw_R": 0.0}, (True, True))
    assert f[6] == pytest.approx(0.9) and f[7] == pytest.approx(0.9)

    cal.switches[9] = False
    f_off = core._fill({"EyePitch_L": 0.0, "EyePitch_R": 0.0, "EyeYaw_L": 0.0, "EyeYaw_R": 0.0}, (True, True))
    assert f_off[6] > f_off[7]


def test_lid_points_and_weights():
    lm = [(0.2, 0.5), (0.8, 0.5), (0.3, 0.40), (0.7, 0.41), (0.3, 0.60), (0.7, 0.61), (0.65, 0.5), (0.5, 0.55)]
    assert F.lid_points(lm, 0) == (0.41, 0.40, 0.61, 0.60)
    assert F.lid_points(lm, 1) == (0.40, 0.41, 0.60, 0.61)
    wo, wi = F.pupil_weights(lm, 1)                       # right eye: outer = pt0
    assert (wo, wi) == pytest.approx((0.25, 0.75))
    assert F.pupil_weights(lm, 0) == pytest.approx((0.75, 0.25))


def test_build_with_synthetic_landmarks():
    core = F.EyeCore(Calibration())
    lm = [(0.2, 0.5), (0.8, 0.5), (0.3, 0.40), (0.7, 0.41), (0.3, 0.60), (0.7, 0.61), (0.5, 0.5), (0.5, 0.55)]
    assert core.build(0.0) is None
    for i in range(20):
        t = i * 0.01
        core.on_landmarks(0, lm, (0.9, 0.0, 0.9), t)
        core.on_landmarks(1, lm, (0.9, 0.0, 0.9), t)
        f = core.build(t)
    assert len(f) == 20 and all(math.isfinite(v) for v in f)
    assert all(-1.0 <= v <= 1.0 for v in f[:4]) and all(0.0 <= v <= 1.0 for v in f[4:])
    later = core.build(10.0)                              # eyes not seen for 10 s
    assert later is None


# ---- mouth (sub_1800bee00 / sub_1800bd5e0 / sub_1800c5ba0)

def test_mouth_mapping_table():
    m = [0.0] * 30
    m[3], m[4] = 0.5, 0.2                      # jaw shift
    m[8], m[9] = 0.1, 0.4                      # mouth shift
    m[15], m[16], m[17], m[23] = 0.6, 0.4, 0.3, 0.25
    m[25], m[26], m[27], m[28], m[29] = 0.7, 0.1, 0.0, 0.3, 0.2
    f = F.map_mouth(m)
    assert f["JawLeft"] == pytest.approx(0.3) and f["JawRight"] == pytest.approx(-0.3)
    assert f["MouthUpperShiftRight"] == pytest.approx(0.3) == f["MouthLowerShiftRight"]
    assert f["LipRaiseUL"] == pytest.approx(0.75 * 0.6) and f["LipDepressDL"] == pytest.approx(0.75 * 0.3)
    assert f["MouthShrugUpper"] == pytest.approx(0.5 * 0.5 * (0.6 + 0.4))
    assert f["TongueLeft"] == pytest.approx(0.6) and f["TongueDown"] == pytest.approx(0.3)
    assert f["TongueRoll"] == 0.2 and f["TongueWide"] == 0.0


def test_mouth_amplitude_slots_follow_cymple():
    from opencymple.calibration import amp_slots
    amps = {"Amp_ShrugLowerAmp": 0.5, "Amp_MouthSmileAmp": 0.6, "Amp_MouthDimpleAmp": 1.6,
            "Amp_MouthFrownAmp": 2.25, "Amp_MouthStretchAmp": 0.7, "Amp_JawShiftAmp": 1.0,
            "Amp_TongueOutAmp": 9.0, "Amp_EyeWide": 0.3}
    slots = amp_slots(amps)
    assert len(slots) == 28 and slots[19] == 5.0                          # clamped to [0, 5]
    assert slots[26] == 0.3                                                # BrowInRaise falls back to EyeWide
    f = F.apply_mouth_amps(F.map_mouth([0.2] * 30), slots[:23])
    # slots 14..18 are read for Smile, Dimple, Frown, Stretch, ShrugLower (key order differs)
    assert f["MouthSmileLeft"] == pytest.approx(0.2 * 0.5)
    assert f["MouthDimpleLeft"] == pytest.approx(0.2 * 0.6)
    assert f["MouthFrownLeft"] == pytest.approx(0.2 * 1.6)
    assert f["MouthStretchLeft"] == pytest.approx(0.2 * 2.25)
    assert f["MouthShrugLower"] == pytest.approx(0.2 * 0.7)
    assert f["JawLeft"] == 0.0 and f["JawRight"] == 0.0                   # 0.2 - 0.2, x 2
    assert f["TongueOut"] == 1.0                                           # clamped to [0, 1]


def test_mouth_filter_params_and_core():
    assert F.mouth_filter_params(0.0) == pytest.approx((9.0, 0.12))
    assert F.mouth_filter_params(0.25) == pytest.approx((5.5, 0.075))
    assert F.mouth_filter_params(1.0) == pytest.approx((2.0, 0.03))
    core = F.MouthCore(Calibration())
    assert core.build(0.0) is None
    core.on_values([float("nan")] + [1.5] + [0.4] * 28)
    f = core.build(0.0)
    assert f["CheekPuffLeft"] == 0.0 and f["CheekPuffRight"] == 1.0       # NaN -> 0, clamp to 1
    assert f["JawOpen"] == pytest.approx(0.4)


def test_live_reconfigure_keeps_filter_state():
    from opencymple.gaze import OneEuro, gaze_filter_params
    f = OneEuro(4.0, 0.06)
    f(0.0, 0.0)
    f(1.0, 0.02)
    x = f.x
    f.set_params(1.8, 0.02)
    assert f.x == x and (f.min_cutoff, f.beta) == (1.8, 0.02)

    cal = Calibration()
    core = F.EyeCore(cal)
    cal.eye_gaze_filter, cal.eye_gaze_amplitude, cal.eye_expression_filter = 0.2, 0.7, 0.5
    cal.amps = {"Amp_EyeWide": 2.0}
    core.configure()
    assert core.gaze.filters[0].min_cutoff == gaze_filter_params(0.2)[0] and core.gaze.amplitude == 0.7
    assert core.lid_filters[0].min_cutoff == pytest.approx(F.expression_filter_params(0.5)[0])
    assert core.amp["Amp_EyeWide"] == 2.0

    mouth = F.MouthCore(cal)
    cal.mouth.filter = 0.5
    cal.amps = {"Amp_ShrugLowerAmp": 3.0}             # slot 14 = what the Smile slider sets
    mouth.configure()
    assert mouth.filters[0].min_cutoff == pytest.approx(2.0) and mouth.slots[14] == 3.0


def test_mouth_roi_resets_when_ui_changes_it():
    import numpy as np
    from opencymple.calibration import MouthCalibration
    from opencymple.mouth import MouthV1Tracker

    class Model:
        def __init__(self, out):
            self.out = out

        def run(self, x):
            return {"o": self.out}

    quad = np.float32([0.2, 0.2, 0.2, 0.8, 0.8, 0.2, 0.8, 0.8])
    cal = MouthCalibration(auto_roi=True)
    tr = MouthV1Tracker(Model(np.zeros(30, np.float32)), Model(quad), cal)
    frame = np.full((120, 160), 128, np.uint8)
    assert tr.process(frame, now_ms=0).quad is not None
    cal.auto_roi = False                                  # unticked in the window
    obs = tr.process(frame, now_ms=10)
    assert obs.quad is None and obs.rect is not None
    cal.auto_roi = True
    assert tr.process(frame, now_ms=20).quad is not None
    cal.rotation = 90.0                                   # the quad was found on the old rotation
    tr.last_roi_ms = 20                                   # within the 1 s ROI interval
    obs = tr.process(frame, now_ms=30)
    assert obs.quad is not None and tr.last_roi_ms == 30  # re-detected at once


def test_is_pupil_found_and_eyelid_squint_mode():
    import numpy as np
    from opencymple.eye import is_pupil_found

    open_lm = [(0.2, 0.5), (0.8, 0.5), (0.35, 0.40), (0.65, 0.40), (0.35, 0.60), (0.65, 0.60), (0.5, 0.50), (0.5, 0.55)]
    assert is_pupil_found(open_lm, 0)
    lit_crop = np.full((96, 96), 150, np.uint8)
    lit_crop[44:52, 44:52] = 40
    assert is_pupil_found(open_lm, 0, lit_crop)

    # Non-finite, out of crop, or outside upper/lower lids -> not found
    bad_nan = list(open_lm)
    bad_nan[6] = (float("nan"), 0.5)
    assert not is_pupil_found(bad_nan, 0)
    bad_oob = list(open_lm)
    bad_oob[6] = (1.1, 0.5)
    assert not is_pupil_found(bad_oob, 0)
    above_lid = list(open_lm)
    above_lid[6] = (0.5, 0.35)
    assert not is_pupil_found(above_lid, 0)
    below_lid = list(open_lm)
    below_lid[6] = (0.5, 0.65)
    assert not is_pupil_found(below_lid, 0)

    # Narrow opening with no dark pupil visible in crop -> not found
    squint_lm = [(0.2, 0.5), (0.8, 0.5), (0.35, 0.46), (0.65, 0.46), (0.35, 0.56), (0.65, 0.56), (0.5, 0.51), (0.5, 0.55)]
    bright_crop = np.full((96, 96), 150, np.uint8)
    assert not is_pupil_found(squint_lm, 0, bright_crop)
    assert not is_pupil_found(open_lm, 0, np.full((96, 96), 10, np.uint8))  # dark / headset-off crop

    # Eyelid fallback squint mode: normal pupils keep gaze; disappeared pupils center vertical gaze
    cal = Calibration(precise_gaze=False, eye_squint_comp_mode="eyelids", eye_squint_gaze_compensation=0.8)
    for e in cal.eyes:
        e.range_yaw = (-0.2, 0.0, 0.2)
        e.range_pitch = (-0.2, 0.0, 0.2)
        e.squint_values = (0.0, 0.1, 1.0)
    core = F.EyeCore(cal)
    look_up_left = [(0.2, 0.5), (0.8, 0.5), (0.35, 0.38), (0.65, 0.38), (0.35, 0.62), (0.65, 0.62),
                    (0.58, 0.43), (0.5, 0.50)]
    for i in range(10):
        t = i * 0.02
        core.on_landmarks(0, look_up_left, (0.0, 0.0, 0.0), t, pupil_found=True)
        core.on_landmarks(1, look_up_left, (0.0, 0.0, 0.0), t, pupil_found=True)
        f = core.build(t)
    assert f[0] > 0.3 and f[2] < -0.2

    # When both pupils disappear, pitch and yaw settle to center (0.0, 0.0)
    for i in range(10, 60):
        t = i * 0.02
        core.on_landmarks(0, squint_lm, (0.0, 0.0, 0.0), t, pupil_found=False)
        core.on_landmarks(1, squint_lm, (0.0, 0.0, 0.0), t, pupil_found=False)
        f = core.build(t)
    assert all(abs(f[j]) < 0.05 for j in range(4))


def test_fake_pupil_depends_on_eyelid_openness():
    cal = Calibration(precise_gaze=False)
    for e in cal.eyes:
        e.center_refs = (0.4, 0.4, 0.6, 0.6)
        e.lid_values = (0.16, 0.04, 0.20)
        e.neutral = (0.0, 0.0, 0.0)
    cal.amps = {"Amp_EyeWide": 1.0}
    core = F.EyeCore(cal)

    def run_pose(uo, lo, widen_expr):
        lm = [(0.2, 0.5), (0.8, 0.5), (0.35, uo), (0.65, uo), (0.35, lo), (0.65, lo), (0.5, 0.5), (0.5, 0.55)]
        for i in range(80):
            t = i * 0.02
            core.on_landmarks(0, lm, (widen_expr, 0.0, 0.0), t, pupil_found=True)
            core.on_landmarks(1, lm, (widen_expr, 0.0, 0.0), t, pupil_found=True)
            f = core.build(t)
        return f

    # Off by default -> Eye_Pupil stays 0.0
    f_off = run_pose(0.45, 0.55, 0.0)
    assert f_off[4] == 0.0 and f_off[5] == 0.0

    core.fake_pupil = True
    f_wide = run_pose(0.40, 0.60, 1.0)
    core.reset()
    core.fake_pupil = True
    f_relaxed = run_pose(0.40, 0.60, 0.0)
    core.reset()
    core.fake_pupil = True
    f_squint = run_pose(0.46, 0.54, 0.0)
    core.reset()
    core.fake_pupil = True
    f_closed = run_pose(0.49, 0.51, 0.0)
    assert f_wide[4] < f_relaxed[4] < f_squint[4] < f_closed[4]
    assert f_wide[4] == pytest.approx(0.0, abs=0.02)
    assert f_relaxed[4] == pytest.approx(0.5, abs=0.02)
    assert f_closed[4] == pytest.approx(1.0, abs=0.02)


def test_pipeline_tracking_toggles_isolate_eye_and_mouth():
    from types import SimpleNamespace
    import numpy as np
    from opencymple import protocol as P
    from opencymple.params import FIELDS
    from opencymple.pipeline import Pipeline

    p = Pipeline({}, Calibration())
    p.afk.enabled = True
    p.afk.on_eye(SimpleNamespace(eye=0, crop=np.full((96, 96), 12, np.uint8), t=0.0))
    lm = [(0.2, 0.5), (0.8, 0.5), (0.35, 0.4), (0.65, 0.4), (0.35, 0.6), (0.65, 0.6), (0.5, 0.5), (0.5, 0.55)]
    p.face.on_landmarks(0, lm, (0.0, 0.0, 0.0), 0.1)
    p.mouth_core.on_values([0.8] * 30)
    assert p.build_packet(0.2) is not None

    # Disabling eye tracking suppresses AFK so mouth tracking continues, and freezes eye fields
    p.set_eye_enabled(False)
    assert not p.afk.away
    pkt = p.build_packet(5.0)
    assert pkt is not None and "EyeYaw_L" in pkt and pkt["JawOpen"] > 0.0
    assert p.snapshot()["gaze"] is not None

    # Disabling mouth tracking too keeps sending frozen eye and mouth fields
    p.set_mouth_enabled(False)
    pkt2 = p.build_packet(5.1)
    assert pkt2 is not None and "EyeYaw_L" in pkt2 and pkt2["JawOpen"] > 0.0
    assert p.snapshot()["mouth_fields"] is not None

    # Frames for disabled streams are ignored
    p.on_frame(SimpleNamespace(stream=0, seq=1, jpeg=b"", source="x", t=5.2))
    p.on_frame(SimpleNamespace(stream=P.MOUTH_V1_STREAM, seq=1, jpeg=b"", source="x", t=5.2))
    assert not p.workers
