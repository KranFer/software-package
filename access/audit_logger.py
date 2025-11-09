import os
import time
import json
import tempfile
import nacl.signing
import yaml

from access.capability import issue_ct, verify_ct, CapabilityToken
from access.policy_engine import PolicyEngine


def ct_to_dict(ct: CapabilityToken) -> dict:
    """Преобразование CapabilityToken в сериализуемый словарь"""
    # Преобразуем bytes в строки
    scope = ct.scope.decode() if isinstance(ct.scope, bytes) else ct.scope
    issuer = ct.issuer.hex() if isinstance(ct.issuer, bytes) else ct.issuer
    sig = ct.sig.hex() if isinstance(ct.sig, bytes) else ct.sig

    # Если rights — bytes, преобразуем в список строк через запятую
    if isinstance(ct.rights, bytes):
        rights = ct.rights.decode().split(",")
    else:
        rights = ct.rights

    return {
        "scope": scope,
        "rights": rights,
        "expiry": ct.expiry,
        "issuer": issuer,
        "sig": sig
    }


class AuditLogger:
    def __init__(self, path: str, rotate_mb: int = 50, buffer_size: int = 100):
        self.path = path
        self.rotate_mb = rotate_mb
        self.buffer_size = buffer_size
        self._buffer = []

        dir_name = os.path.dirname(path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)

        self._file = open(self.path, "a", encoding="utf-8")

    def _rotate_if_needed(self):
        if os.path.getsize(self.path) >= self.rotate_mb * 1024 * 1024:
            self._file.close()
            i = 1
            while True:
                new_name = f"{self.path}.{i}"
                if not os.path.exists(new_name):
                    os.rename(self.path, new_name)
                    break
                i += 1
            self._file = open(self.path, "a", encoding="utf-8")

    def _flush_buffer(self):
        if not self._buffer:
            return
        for event in self._buffer:
            json.dump(event, self._file)
            self._file.write("\n")
        self._file.flush()
        self._buffer.clear()
        self._rotate_if_needed()

    def write(self, event: dict):
        """
        Записывает событие в лог только если skip_audit=False.
        """
        if event.get("skip_audit", False):
            return  # пропускаем запись

        # Делаем deepcopy через JSON для безопасной сериализации
        safe_event = json.loads(json.dumps(event, default=str))
        self._buffer.append(safe_event)

        if len(self._buffer) >= self.buffer_size:
            self._flush_buffer()

    def get_all_entries(self) -> list[dict]:
        """Читает все события из лог-файла построчно"""
        self._flush_buffer()  # на случай несохранённых записей
        entries = []
        if not os.path.exists(self.path):
            return entries
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"[AuditLogger] Skipping invalid line: {line}")
        return entries

    def close(self):
        self._flush_buffer()
        if self._file:
            self._file.close()
            self._file = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

