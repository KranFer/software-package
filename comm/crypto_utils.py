import nacl.signing
import os
import time

def sign(msg: bytes, sk: bytes) -> bytes:
    signer = nacl.signing.SigningKey(sk)
    return signer.sign(msg).signature

def verify(msg: bytes, sig: bytes, pk: bytes) -> bool:
    try:
        verify_key = nacl.signing.VerifyKey(pk)
        verify_key.verify(msg, sig)
        return True
    except Exception:
        return False

def generate_nonce() -> bytes:
    return os.urandom(16)

def check_timestamp(ts: float, now: float, max_diff: float = 5.0) -> bool:
    return abs(now - ts) <= max_diff
