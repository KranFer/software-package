from .capability import CapabilityToken, issue_ct, verify_ct
from .policy_engine import PolicyEngine, PolicyDecision
import time

cdef class PEP:
    cdef object pdp
    cdef object ra_proxy       # RAManager
    cdef object audit          # AuditLogger
    cdef object trust_engine   # TrustEngine
    cdef double min_trust_broadcast
    cdef dict ct_cache         # task_id -> CapabilityToken

    def __cinit__(self, object pdp, object ra_proxy, object audit,
                  object trust_engine, double min_trust_broadcast):
        self.pdp = pdp
        self.ra_proxy = ra_proxy
        self.audit = audit
        self.trust_engine = trust_engine
        self.min_trust_broadcast = min_trust_broadcast
        self.ct_cache = {}

    cpdef bint enforce(self, str action, dict subject, dict obj, dict ctx):
        cdef double ts = ctx.get("ts", time.time())
        cdef int subject_id = subject.get("id", -1)
        cdef int region_id = subject.get("region_id", -1)
        cdef int task_id = obj.get("task_id", -1)

        # Пропуск всего, если skip_audit=True (например, на cooldown)
        if ctx.get("skip_audit", False):
            # НЕ логируем, не выполняем действие
            # возвращаем None вместо False — значит "нет решения"
            return False

        # Основная логика PDP
        cdef object dec = self.pdp.evaluate(subject, obj, ctx, action)
        if not dec.permit:
            self._audit_log(ts, subject_id, action, "Deny", dec.reason, task_id, region_id)
            return False

        # Для TAKE_TASK проверка доверия и RA
        cdef double trust_score
        cdef object res
        cdef object ct

        if action == "TAKE_TASK":
            trust_score = float(subject.get("trust_score", 1.0))
            if trust_score < self.min_trust_broadcast:
                self._audit_log(ts, subject_id, action, "Deny", {"code": "LOW_TRUST"}, task_id, region_id)
                return False

            res = self.ra_proxy.access_request({
                "action": action,
                "subject": subject,
                "object": obj,
                "ctx": ctx
            })
            if res.get("decision") != "Permit":
                self._audit_log(ts, subject_id, action, "Deny", res.get("reason"), task_id, region_id)
                return False

            # Сохраняем CT
            ct = res.get("issued_CT")
            if ct is not None:
                self.ct_cache[task_id] = ct

        # Лог успешного разрешения
        self._audit_log(ts, subject_id, action, "Permit", {}, task_id, region_id,
                        ct_meta=self.ct_cache.get(task_id, {}))
        return True




    cdef void _audit_log(self, double ts, int agent_id, str action,
                          str decision, object reason, int task_id, int region_id,
                          ct_meta=None):
        if ct_meta is None:
            ct_meta = {}
        self.audit.write({
            "ts": ts,
            "agent_id": agent_id,
            "action": action,
            "decision": decision,
            "reason": reason,
            "ct_meta": ct_meta,
            "task_id": task_id,
            "region_id": region_id
        })

    cpdef object get_ct(self, int task_id):
        return self.ct_cache.get(task_id, None)
