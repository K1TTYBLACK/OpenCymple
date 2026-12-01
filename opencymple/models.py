"""Load Cymple's obfuscated ONNX models straight from the shipped model/*.bin files.

Supports both container formats:
- Legacy v1 (cympleface.dll <= 4.x):
    file  = salt[16] || ciphertext
    h     = FNV-1a-64(passphrase || salt)
    state = [h, h ^ 0x9e3779b97f4a7c15]; discard 10 xorshift128+ outputs
    plain = ciphertext XOR little-endian xorshift128+ stream (last partial word: low bytes)
- v2 CYMMDL02 (cympleface.dll 4.21.9+):
    header[64] = magic("CYMMDL02") | version(u32=2) | model_id(u32) | key_id(u32=1)
                 | payload_len(u64) | salt[16] | nonce[12] | reserved[8]=0
    body       = ciphertext[payload_len] || gcm_tag[16]
    key        = HKDF-SHA256(salt, root_key[model_id], "Cymple/model/v2\\0" || model_id || key_id)
    plain      = AES-256-GCM(key, nonce, aad=header, ct=body)

Decrypted bytes only ever live in memory and are handed to ONNX Runtime directly, as the
original does.
"""
import hashlib
import hmac
import logging
import os
import struct
import threading
import time
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

log = logging.getLogger(__name__)

M64 = (1 << 64) - 1
V2_MAGIC = b"CYMMDL02"
V2_HEADER_LEN = 0x40
V2_TAG_LEN = 0x10
V2_KEY_ID = 1
V2_MAX_PAYLOAD = 0x10000000
V2_INFO_PREFIX = b"Cymple/model/v2\x00"


@dataclass(frozen=True)
class ModelSpec:
    file: str
    passphrase: str
    input_size: int
    model_id: int
    v2_key: bytes


SPECS = {
    "eye_roi": ModelSpec(
        "model0.bin", "Project_Cymple_Face_Eye_Roi", 64, 0,
        bytes.fromhex("38e04bc08d7639bdc2e625605d64ee8bcfc1ffb2ab44d9f6283a289173c59495"),
    ),
    "eye_landmark": ModelSpec(
        "model2.bin", "Project_Cymple_Face_Eye_Landmark", 96, 2,
        bytes.fromhex("b9ced529c8a9a1320113c938f7660cba6f775e45a888969c25a83a4b10adeb36"),
    ),
    "mouth_roi": ModelSpec(
        "model3.bin", "Project_Cymple_Face_MouthV1_Roi", 96, 3,
        bytes.fromhex("b44cfcc0afe957a9881ac417a28d3838d59721cfc01082f425f8a90bef545a16"),
    ),
    "mouth_v1": ModelSpec(
        "model4.bin", "Cymple_Face_Mouth_Blendshapes_V1", 96, 4,
        bytes.fromhex("10d196e16260193904855775f7d90324ce6f57b050bdf693f078b282eee5d98d"),
    ),
    "mouth_v2": ModelSpec(
        "model6.bin", "Cymple_Face_Mouth_Blendshapes_V2", 96, 6,
        bytes.fromhex("f3313b8d39bd670f1b18daa1771f7de24a8c4f2c01035b18e9dff6c8dbe82dd9"),
    ),
}

_V2_KEYS = {s.model_id: s.v2_key for s in SPECS.values()}

# Friendly names for --provider; "auto" stays on CPU because these models are 64-96 px and
# 1.3-4.9 M parameters, where GPU dispatch costs more than it saves.
PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "migraphx": "MIGraphXExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
}


def decrypt_v1(data, passphrase):
    """Decrypt legacy Cymple v1 model container (FNV-1a-64 + xorshift128+)."""
    salt, body = data[:16], data[16:]
    h = 0xCBF29CE484222325
    for b in passphrase.encode() + salt:
        h = ((h ^ b) * 0x100000001B3) & M64
    s0, s1 = h, h ^ 0x9E3779B97F4A7C15

    def stream():
        nonlocal s0, s1
        while True:
            a, b = s0, s1
            s0 = b
            a ^= (a << 23) & M64
            s1 = a ^ b ^ (a >> 17) ^ (b >> 26)
            yield (s1 + b) & M64

    ks = stream()
    for _ in range(10):
        next(ks)
    out = bytearray(body)
    n = len(out) // 8
    words = struct.unpack_from("<%dQ" % n, out)
    struct.pack_into("<%dQ" % n, out, 0, *(w ^ k for w, k in zip(words, ks)))
    if n * 8 < len(out):
        tail = struct.pack("<Q", next(ks))
        for i in range(n * 8, len(out)):
            out[i] ^= tail[i - n * 8]
    return bytes(out)


def decrypt_v2(data, expected_model_id=None, key=None):
    """Decrypt Cymple v2 CYMMDL02 model container (HKDF-SHA256 + AES-256-GCM)."""
    if len(data) < V2_HEADER_LEN + V2_TAG_LEN + 1:
        raise ValueError("Invalid protected model file size")
    magic, version, model_id, key_id, payload_len = struct.unpack_from("<8sIIIQ", data, 0)
    if magic != V2_MAGIC or version != 2 or data[0x38:0x40] != b"\x00" * 8:
        raise ValueError("Invalid protected model header or model identity; v2 required")
    if expected_model_id is not None and model_id != expected_model_id:
        raise ValueError("Model identity mismatch (got %d, expected %d)" % (model_id, expected_model_id))
    if not (1 <= payload_len <= V2_MAX_PAYLOAD) or len(data) != V2_HEADER_LEN + V2_TAG_LEN + payload_len:
        raise ValueError("Invalid protected model size")
    if key_id != V2_KEY_ID:
        raise ValueError("Unknown model key ID: %d" % key_id)
    root_key = key if key is not None else _V2_KEYS.get(model_id)
    if root_key is None:
        raise ValueError("Unknown model ID: %d" % model_id)
    salt = data[0x1C:0x2C]
    nonce = data[0x2C:0x38]
    aad = data[:V2_HEADER_LEN]
    prk = hmac.new(salt, root_key, hashlib.sha256).digest()
    info = V2_INFO_PREFIX + data[0x0C:0x14] + b"\x01"
    aes_key = hmac.new(prk, info, hashlib.sha256).digest()
    try:
        return AESGCM(aes_key).decrypt(nonce, data[V2_HEADER_LEN:], aad)
    except Exception as e:
        raise ValueError("Model authentication failed") from e


def decrypt(data, passphrase=None, expected_model_id=None):
    """Decrypt either v2 (CYMMDL02) or legacy v1 Cymple model bytes."""
    if data[:8] == V2_MAGIC:
        return decrypt_v2(data, expected_model_id=expected_model_id)
    if passphrase is None:
        raise ValueError("Passphrase required for legacy v1 model format")
    return decrypt_v1(data, passphrase)


def resolve_providers(name):
    available = ort.get_available_providers()
    if name in (None, "auto", "cpu"):
        return ["CPUExecutionProvider"]
    ep = PROVIDERS.get(name, name)
    if ep not in available:
        raise RuntimeError("ONNX Runtime provider %s is not available (have: %s). Install the matching "
                           "onnxruntime build, e.g. onnxruntime-gpu or onnxruntime-rocm."
                           % (ep, ", ".join(available)))
    return [ep, "CPUExecutionProvider"]


class Model:
    """One ORT session. `run` is safe to call from several threads (ORT sessions are)."""

    def __init__(self, name, model_dir, providers=("CPUExecutionProvider",), threads=1):
        self.name, self.spec = name, SPECS[name]
        path = os.path.join(model_dir, self.spec.file)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.log_severity_level = 3
        try:
            with open(path, "rb") as f:
                plain = decrypt(f.read(), self.spec.passphrase, expected_model_id=self.spec.model_id)
            self.session = ort.InferenceSession(plain, sess_options=opts, providers=list(providers))
        except Exception as e:
            raise RuntimeError("%s (%s) did not load; wrong file or passphrase?" % (path, e)) from e
        del plain
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.provider = self.session.get_providers()[0]
        self._lock = threading.Lock()
        self.calls, self.total_ms = 0, 0.0

    def run(self, tensor):
        t = time.perf_counter()
        outs = self.session.run(None, {self.input_name: tensor})
        dt = (time.perf_counter() - t) * 1000.0
        with self._lock:
            self.calls += 1
            self.total_ms += dt
        return dict(zip(self.output_names, outs))

    def describe(self):
        i = self.session.get_inputs()[0]
        return "%-12s %s  input %s %s -> %s  [%s]" % (
            self.name, self.spec.file, i.name, i.shape,
            ", ".join("%s %s" % (o.name, o.shape) for o in self.session.get_outputs()), self.provider)


def load_models(model_dir, names, provider="auto", threads=1):
    providers = resolve_providers(provider)
    out = {}
    for name in names:
        t = time.perf_counter()
        out[name] = Model(name, model_dir, providers, threads)
        log.info("loaded %s in %.2fs on %s", name, time.perf_counter() - t, out[name].provider)
    return out


def warmup(model, n=3):
    x = np.zeros((1, 3, model.spec.input_size, model.spec.input_size), np.float32)
    for _ in range(n):
        model.run(x)
