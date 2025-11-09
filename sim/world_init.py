# simulation/init_world.py
import json
from random import uniform
from task.regional_task_manager import RegionalTaskManager
from trust.trust_engine import TrustEngine
from trust.online_buffer import OnlineAgentBuffer
from comm.secure_comm import SecureComm
from access.policy_engine import PolicyEngine
from access.pep import PEP
from access.ra_manager import RAManager
from access.audit_logger import AuditLogger

def init_world(config_path: str):
    with open(f"{config_path}/regions.json", "r") as f:
        regions = json.load(f)

    task_mgr = RegionalTaskManager()
    for i in range(5):
        task_mgr.tasks[i] = task_mgr.TaskRecord(
            id=i,
            pos=(uniform(0, 100), uniform(0, 100), 0.0),
            trust_required=0.5,
            deadline=100.0,
            sensitivity=0.1
        )

    trust_engine = TrustEngine(window_size=10, infer_every_n=5)
    online_buffer = OnlineAgentBuffer(window_size=10)
    secure_comm = SecureComm(trust_engine, min_trust_neighbor=0.5)
    pdp = PolicyEngine(policy_path=f"{config_path}/policy.yaml")
    pep = PEP(pdp, ra_proxy=None, audit=None, trust_engine=trust_engine, min_trust_broadcast=0.5)
    ra_mgr = RAManager(did=b"RA1", sk=b"sk", pk=b"pk", task_mgr=task_mgr, pdp=pdp)
    audit_logger = AuditLogger(path=f"{config_path}/audit.log")

    agents = []
    for i in range(3):
        agents.append({
            "id": i,
            "pos": (uniform(0, 100), uniform(0, 100), 0.0),
            "vel": (uniform(-1, 1), uniform(-1, 1), 0.0),
            "inbox": [],
            "trust_score": 0.5
        })

    return {
        "agents": agents,
        "task_mgr": task_mgr,
        "trust_engine": trust_engine,
        "online_buffer": online_buffer,
        "secure_comm": secure_comm,
        "pep": pep,
        "ra_mgr": ra_mgr,
        "audit_logger": audit_logger
    }
