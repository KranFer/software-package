import os, time, json
import nacl.signing
import yaml
from access.capability import issue_ct, verify_ct, CapabilityToken
from access.policy_engine import PolicyEngine
from access.audit_logger import AuditLogger


def test_capability_token():
    sk = nacl.signing.SigningKey.generate()
    pk = sk.verify_key.encode()
    token = issue_ct(sk.encode(), "task:1", ["TAKE_TASK"], 5)
    assert verify_ct(token, pk) == True
    print("[Test] CapabilityToken OK")


def test_policy_engine(tmp_policy_path="policy_test.yaml"):
    policy = {
        "rules": [
            {
                "action": "TAKE_TASK",
                "subject": {"trust_score_min": 0.3},
                "object": {"sensitivity_max": 0.5},
                "context": {"Dmax": 100},
                "obligations": {"log": True}
            }
        ]
    }
    with open(tmp_policy_path, "w") as f:
        yaml.dump(policy, f)

    pe = PolicyEngine(policy_path=tmp_policy_path)
    subj = {"id": 1, "trust_score": 0.5, "region_id": 0, "pos": (0, 0, 0)}
    obj = {"task_id": 1, "sensitivity": 0.1, "region_id": 0, "pos": (1, 1, 0)}
    ctx = {"ts": time.time(), "Dmax": 10}

    decision = pe.evaluate(subj, obj, ctx, "TAKE_TASK")
    assert decision.permit
    assert isinstance(decision.issued_ct, CapabilityToken)
    print("[Test] PolicyEngine OK")


def test_audit_logger(tmp_path="audit_test.log"):
    # удаляем старый файл, если есть
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    logger = AuditLogger(tmp_path, rotate_mb=1)
    event = {"agent_id":1, "action":"TAKE_TASK", "ts":time.time()}
    logger.write(event)
    logger.close()

    # читаем только непустые строки
    with open(tmp_path, "r") as f:
        lines = [line for line in f.readlines() if line.strip()]

    assert len(lines) == 1
    print("[Test] AuditLogger OK")


if __name__ == "__main__":
    test_capability_token()
    test_policy_engine()
    test_audit_logger()
    print("[Test] All components OK")
