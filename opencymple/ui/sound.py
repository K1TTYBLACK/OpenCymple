"""Very light UI sound effects for calibration and recentering."""
import logging
import math
import os
import shutil
import struct
import subprocess
import tempfile
import wave

log = logging.getLogger(__name__)

SAMPLE_RATE = 44100
CUES = {
    "trigger": [(659.25, 32, 0)],                      # light crisp click on trigger pull
    "capture": [(880.0, 40, 0)],                       # soft confirm tick on point capture
    "done": [(659.25, 55, 18), (987.77, 110, 0)],      # gentle ascending two-note completion chime
    "error": [(329.63, 50, 20), (261.63, 85, 0)],      # soft muted low cue on skip / failure
}


def _write_tone_wav(path, notes, amp=3000, rate=SAMPLE_RATE):
    """Write a gentle 16-bit mono PCM WAV from [(freq_hz, duration_ms, gap_ms), ...]."""
    frames = bytearray()
    attack = max(1, int(rate * 0.003))                  # 3 ms fade-in avoids an initial click
    for freq, ms, gap_ms in notes:
        n = max(1, int(rate * ms / 1000))
        decay = 4.5 / n                                 # smooth exponential fade to ~1% at the end
        for k in range(n):
            env = min(1.0, k / attack) * math.exp(-k * decay)
            sample = int(amp * env * math.sin(2.0 * math.pi * freq * k / rate))
            frames += struct.pack("<h", max(-32767, min(32767, sample)))
        if gap_ms > 0:
            frames += b"\0\0" * int(rate * gap_ms / 1000)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))


class SoundEffects:
    """Short, non-blocking UI cues played via PipeWire, PulseAudio, or ALSA."""

    def __init__(self, enabled=None):
        if enabled is None:
            enabled = not os.environ.get("PYTEST_CURRENT_TEST")
        self.player = (shutil.which("pw-play") or shutil.which("paplay") or shutil.which("aplay")) if enabled else None
        self._dir = None
        self.files = {}
        self._procs = []
        if not self.player:
            return
        try:
            self._dir = tempfile.mkdtemp(prefix="opencymple-sfx-")
            for name, notes in CUES.items():
                path = os.path.join(self._dir, name + ".wav")
                _write_tone_wav(path, notes)
                self.files[name] = path
        except OSError as e:
            log.debug("sound effects disabled: %s", e)
            self.close()

    def play(self, name):
        path = self.files.get(name)
        if not self.player or not path:
            return
        self._procs = [p for p in self._procs if p.poll() is None]
        try:
            self._procs.append(subprocess.Popen(
                [self.player, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        except OSError as e:
            log.debug("sound playback failed: %s", e)

    def close(self):
        self.player = None
        self.files.clear()
        for p in self._procs:
            p.poll()
        self._procs.clear()
        if self._dir:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None
