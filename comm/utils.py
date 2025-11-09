# comm/utils.py
import time

def monotonic_time() -> float:
    """Возвращает текущее монотонное время в секундах"""
    return time.monotonic()
