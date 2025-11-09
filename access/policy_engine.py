import nacl.signing
import yaml
import math
import time
from typing import Dict, Any, Optional, Tuple
from access.capability import CapabilityToken, issue_ct


class PolicyDecision:
    """Результат проверки политики"""
    __slots__ = ("permit", "obligations", "reason", "issued_ct")

    def __init__(self, permit: bool, obligations: dict, reason: dict,
                 issued_ct: Optional[CapabilityToken] = None):
        self.permit = permit
        self.obligations = obligations or {}
        self.reason = reason or {}
        self.issued_ct = issued_ct


class PolicyEngine:
    """Policy Decision Point (PDP) для контроля доступа"""

    def __init__(self, policy_path: str, issuer_sk: Optional[bytes] = None):
        self.policy_path = policy_path
        self.rules: list[dict] = []
        self._cache: dict[Tuple, PolicyDecision] = {}

        # Генерация ключа подписи
        if issuer_sk is None:
            sk = nacl.signing.SigningKey.generate()
            self.issuer_sk: bytes = sk.encode()
        elif len(issuer_sk) == 32:
            self.issuer_sk = issuer_sk
        else:
            raise ValueError("issuer_sk must be 32 bytes")

        self._load_policy()

    def _load_policy(self) -> None:
        """Загрузка YAML с политиками"""
        try:
            with open(self.policy_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            self.rules = data.get("rules", [])
            print(f"[PolicyEngine] Loaded {len(self.rules)} rules from {self.policy_path}")
        except Exception as e:
            print(f"[PolicyEngine] Error loading policy: {e}")
            self.rules = []

    def _deny(self, code: str, obligations: dict = None) -> PolicyDecision:
        return PolicyDecision(False, obligations or {}, {"code": code})

    def _check_cache(self, key: Tuple) -> Optional[PolicyDecision]:
        decision = self._cache.get(key)
        if not decision:
            return None
        if decision.issued_ct and time.time() >= decision.issued_ct.expiry:
            self._cache.pop(key, None)
            return None
        return decision

    def _distance_exceeded(self, subj_pos, obj_pos, dmax) -> bool:
        # Используем квадрат расстояния, чтобы убрать sqrt
        dx = subj_pos[0] - obj_pos[0]
        dy = subj_pos[1] - obj_pos[1]
        dz = subj_pos[2] - obj_pos[2]
        return (dx*dx + dy*dy + dz*dz) > dmax*dmax

    def evaluate(self, subject: Dict[str, Any], obj: Dict[str, Any],
                 ctx: Dict[str, Any], action: str) -> PolicyDecision:

        # Улучшенный ключ кэша: trust_score округлённый + чувствительность + позиции
        key = (
            subject.get("id"),
            obj.get("task_id", 0),
            action,
            round(subject.get("trust_score", 0.0), 2),
            obj.get("sensitivity", 0.0),
            tuple(subject.get("pos", (0,0,0))),
            tuple(obj.get("pos", (0,0,0))),
        )
        cached = self._check_cache(key)
        if cached:
            return cached

        for rule in self.rules:
            if rule.get("action") != action:
                continue

            obligations = rule.get("obligations", {})

            # --- subject checks ---
            sub_rules = rule.get("subject", {})
            if subject.get("trust_score", 0.0) < sub_rules.get("trust_score_min", 0.0):
                return self._cache.setdefault(key, self._deny("LOW_TRUST", obligations))
            if sub_rules.get("region_match", False) and subject.get("region_id") != obj.get("region_id"):
                return self._cache.setdefault(key, self._deny("REGION_MISMATCH", obligations))

            # --- object checks ---
            obj_rules = rule.get("object", {})
            if obj.get("sensitivity", 0.0) > obj_rules.get("sensitivity_max", 1.0):
                return self._cache.setdefault(key, self._deny("SENSITIVITY_EXCEEDED", obligations))

            # --- context checks ---
            ctx_rules = rule.get("context", {})
            dmax = ctx_rules.get("Dmax", math.inf)
            if "pos" in subject and "pos" in obj and dmax != math.inf:
                if self._distance_exceeded(subject["pos"], obj["pos"], dmax):
                    return self._cache.setdefault(key, self._deny("DMAX_EXCEEDED", obligations))

            # --- permit (генерируем CT только если разрешено) ---
            issued_ct = issue_ct(
                self.issuer_sk,
                f"task:{obj.get('task_id', 0)}",
                rights=[action],
                ttl_sec=60.0
            )
            decision = PolicyDecision(True, obligations, {}, issued_ct)
            return self._cache.setdefault(key, decision)

        # --- no matching rule ---
        return self._cache.setdefault(key, self._deny("NO_RULE"))
