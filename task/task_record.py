from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional
import json

@dataclass
class TaskRecord:
    id: int
    pos: Tuple[float, float, float]
    owner: Optional[int] = None
    assigned: Optional[int] = None
    trust_required: float = 0.0
    deadline: float = 0.0
    sensitivity: float = 0.0
    history: List[Tuple[float, int, str]] = None

    def __post_init__(self):
        if self.history is None:
            self.history = []

    def add_history(self, ts: float, agent_id: int, action: str):
        self.history.append((ts, agent_id, action))

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @staticmethod
    def from_dict(data: dict) -> "TaskRecord":
        return TaskRecord(
            id=data["id"],
            pos=tuple(data["pos"]),
            owner=data.get("owner"),
            assigned=data.get("assigned"),
            trust_required=data.get("trust_required", 0.0),
            deadline=data.get("deadline", 0.0),
            sensitivity=data.get("sensitivity", 0.0),
            history=[tuple(h) for h in data.get("history", [])]
        )

    @staticmethod
    def from_json(js: str) -> "TaskRecord":
        return TaskRecord.from_dict(json.loads(js))
