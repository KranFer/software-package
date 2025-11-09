import json
from typing import List, Tuple

class Region:
    def __init__(self, region_id: int, polygon: List[Tuple[float, float]]):
        self.id = region_id
        self.polygon = polygon

    def contains(self, x: float, y: float) -> bool:
        n = len(self.polygon)
        inside = False
        px, py = self.polygon[0]
        for i in range(1, n + 1):
            sx, sy = self.polygon[i % n]
            if ((sy > y) != (py > y)) and (x < (px - sx) * (y - sy) / (py - sy + 1e-12) + sx):
                inside = not inside
            px, py = sx, sy
        return inside

class TaskPartition:
    def __init__(self, regions_json_path: str):
        with open(regions_json_path, 'r') as f:
            data = json.load(f)
        self.regions = [Region(r["id"], r["polygon"]) for r in data["regions"]]

    def get_region_id(self, x: float, y: float) -> int:
        for region in self.regions:
            if region.contains(x, y):
                return region.id
        return -1

# глобальный объект для удобства
task_partition = None

def init_task_partition(regions_json_path: str):
    global task_partition
    task_partition = TaskPartition(regions_json_path)

def get_region_id(x: float, y: float) -> int:
    global task_partition
    if task_partition is None:
        return -1
    return task_partition.get_region_id(x, y)
