"""Unit tests for v1 and v2 (CYMMDL02) model container decryption."""
import hashlib
import hmac
import struct

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from opencymple.models import SPECS, V2_INFO_PREFIX, V2_KEY_ID, V2_MAGIC, decrypt, decrypt_v1, decrypt_v2


def _encrypt_v2(plaintext, model_id, key, *, version=2, key_id=V2_KEY_ID, reserved=b"\x00" * 8):
    salt = b"\x11" * 16
    nonce = b"\x22" * 12
    header = struct.pack(
        "<8sIIIQ", V2_MAGIC, version, model_id, key_id, len(plaintext)
    ) + salt + nonce + reserved
    prk = hmac.new(salt, key, hashlib.sha256).digest()
    info = V2_INFO_PREFIX + struct.pack("<II", model_id, key_id) + b"\x01"
    aes_key = hmac.new(prk, info, hashlib.sha256).digest()
    ct_and_tag = AESGCM(aes_key).encrypt(nonce, plaintext, header)
    return header + ct_and_tag


def test_decrypt_v1_roundtrip():
    salt = b"0123456789abcdef"
    plain = b"fake-onnx-payload-with-tail-bytes"
    # decrypt_v1 is a symmetric XOR stream: encrypting with the same salt+passphrase gives ciphertext
    ct_body = decrypt_v1(salt + plain, "Project_Cymple_Face_Eye_Roi")
    assert ct_body != plain
    assert decrypt(salt + ct_body, "Project_Cymple_Face_Eye_Roi") == plain


@pytest.mark.parametrize("spec", list(SPECS.values()), ids=list(SPECS.keys()))
def test_decrypt_v2_roundtrip_all_models(spec):
    plain = b"onnx-test-payload-" + spec.file.encode()
    blob = _encrypt_v2(plain, spec.model_id, spec.v2_key)
    assert decrypt(blob, spec.passphrase, expected_model_id=spec.model_id) == plain
    assert decrypt(blob) == plain


def test_decrypt_v2_rejects_bad_headers_and_tampering():
    spec = SPECS["eye_landmark"]
    plain = b"secret-model-bytes"
    valid = _encrypt_v2(plain, spec.model_id, spec.v2_key)

    with pytest.raises(ValueError, match="size"):
        decrypt_v2(valid[:70])
    with pytest.raises(ValueError, match="v2 required"):
        decrypt_v2(_encrypt_v2(plain, spec.model_id, spec.v2_key, version=1))
    with pytest.raises(ValueError, match="v2 required"):
        decrypt_v2(_encrypt_v2(plain, spec.model_id, spec.v2_key, reserved=b"\x01" + b"\x00" * 7))
    with pytest.raises(ValueError, match="mismatch"):
        decrypt_v2(valid, expected_model_id=0)
    with pytest.raises(ValueError, match="key ID"):
        decrypt_v2(_encrypt_v2(plain, spec.model_id, spec.v2_key, key_id=99))

    tampered = bytearray(valid)
    tampered[-1] ^= 0xFF
    with pytest.raises(ValueError, match="authentication"):
        decrypt_v2(bytes(tampered), expected_model_id=spec.model_id)
