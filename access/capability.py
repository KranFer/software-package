from dataclasses import dataclass
from typing import List
import time
import nacl.signing
import nacl.encoding

@dataclass(frozen=True)
class CapabilityToken:
    scope: bytes          # область действия токена
    rights: bytes         # сериализованный список разрешённых операций
    expiry: float         # timestamp окончания действия
    issuer: bytes         # публичный ключ эмитента
    sig: bytes            # подпись токена

def issue_ct(issuer_sk: bytes, scope: str, rights: List[str], ttl_sec: float) -> CapabilityToken:
    """
    Быстрый выпуск CapabilityToken.
    """
    signer = nacl.signing.SigningKey(issuer_sk)
    expiry = time.time() + ttl_sec

    rights_bytes = ",".join(rights).encode("utf-8")
    scope_bytes = scope.encode("utf-8")
    payload = scope_bytes + b"|" + rights_bytes + b"|" + str(expiry).encode("utf-8")

    sig = signer.sign(payload).signature
    issuer_pk = signer.verify_key.encode()

    return CapabilityToken(scope_bytes, rights_bytes, expiry, issuer_pk, sig)

def verify_ct(ct: CapabilityToken, issuer_pk: bytes) -> bool:
    """
    Проверка подписи и срока действия токена.
    """
    if time.time() >= ct.expiry:
        return False

    try:
        verify_key = nacl.signing.VerifyKey(issuer_pk)
        payload = ct.scope + b"|" + ct.rights + b"|" + str(ct.expiry).encode("utf-8")
        verify_key.verify(payload, ct.sig)
        return True
    except Exception:
        return False
