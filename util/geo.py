from typing import List, Tuple

def point_in_region(x: float, y: float, regions: List[dict]) -> int:
    """
    Определяет id региона, которому принадлежит точка (x,y).

    regions: [{"id":int, "polygon": [(x1,y1),...]}]
    Возвращает id региона или -1, если ни один регион не содержит точку.
    """

    def point_in_polygon(px, py, polygon: List[Tuple[float, float]]) -> bool:
        """Алгоритм 'луч': проверяем число пересечений с рёбрами"""
        inside = False
        n = len(polygon)
        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]
            if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi):
                inside = not inside
            j = i
        return inside

    for region in regions:
        if point_in_polygon(x, y, region["polygon"]):
            return region["id"]
    return -1
