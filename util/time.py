import time

def monotonic_time() -> float:
    """
    Возвращает монотонное время в секундах.
    Используется для таймаутов, TTL и измерения интервалов.
    """
    return time.monotonic()

def current_ts() -> float:
    """
    Текущее системное время (UNIX timestamp)
    для логов и аудита.
    """
    return time.time()
