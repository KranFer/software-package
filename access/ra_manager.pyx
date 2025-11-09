from .capability import CapabilityToken, issue_ct
from .policy_engine import PolicyEngine
import time

cdef class RAManager:
    cdef object pdp
    cdef object task_mgr
    cdef bytes did
    cdef bytes sk, pk
    cdef dict neighbors_ra   # did -> RAManager proxy

    def __cinit__(self, bytes did, bytes sk, bytes pk, object task_mgr, object pdp):
        self.did = did
        self.sk = sk
        self.pk = pk
        self.task_mgr = task_mgr
        self.pdp = pdp
        self.neighbors_ra = {}

    cpdef dict access_request(self, dict req):
        """
        req: {"action":str,"subject":dict,"object":dict,"ctx":dict}
        Возвращает {"decision":"Permit/Deny","issued_CT":CapabilityToken or None, "reason":dict}
        """
        action = req.get("action")
        subject = req.get("subject")
        obj = req.get("object")
        ctx = req.get("ctx", {})

        # 1) Проверка PDP
        dec = self.pdp.evaluate(subject, obj, ctx, action)
        if not dec.permit:
            return {"decision": "Deny", "issued_CT": None, "reason": dec.reason}

        # 2) Если TAKE_TASK — создаем CT
        issued_ct = None
        if action == "TAKE_TASK":
            scope_str = f"TASK:{obj['task_id']}"
            rights = ["TAKE", "RETURN"]
            ttl_sec = ctx.get("capability_ttl_sec", 30.0)
            issued_ct = issue_ct(self.sk, scope_str, rights, ttl_sec)
            self.task_mgr.mark_taken(obj["task_id"], subject["id"], ctx.get("ts", time.time()))

        # 3) RETURN_TASK — помечаем задачу возвращенной
        elif action == "RETURN_TASK":
            self.task_mgr.mark_returned(obj["task_id"], subject["id"], ctx.get("ts", time.time()), "RETURN")

        return {"decision": "Permit", "issued_CT": issued_ct, "reason": {}}

    cpdef void start_auction_if_overloaded(self):
        if not self.task_mgr.overloaded():
            return
        for neighbor_did, neighbor in self.neighbors_ra.items():
            neighbor.on_bid({
                "from_ra": self.did,
                "tasks_to_transfer": [],
                "ts": time.time()
            })

    cpdef void on_bid(self, dict bid_msg):
        print(f"[RA {self.did}] Received bid from {bid_msg.get('from_ra')}")
