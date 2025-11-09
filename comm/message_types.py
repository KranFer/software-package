# Пример формата сообщений для симуляции
# Все сообщения представлены как dict. Поля можно расширять по мере необходимости.

# Первичное приветствие агента при входе в регион
HELLO = {
    "agent_id": 0,   # int, уникальный ID агента
    "ts": 0.0        # float, время отправки (monotonic)
}

# Используется для проверки подлинности (challenge-response)
CHALLENGE = {
    "nonce": 0,      # int, случайное число для предотвращения replay
    "ts": 0.0        # float, время генерации
}

# Ответ на challenge
RESPONSE = {
    "sig": b"",      # подпись ответа (bytes)
    "ts": 0.0        # время подписания
}

# Запрос доступа к действию/задаче
ACCESS_REQ = {
    "action": "TAKE_TASK",    # str, действие
    "subject": {},            # dict, атрибуты агента {"id":int,"trust_score":float,"region_id":int}
    "object": {},             # dict, атрибуты объекта/задачи {"task_id":int,"pos":(x,y,z),...}
    "ctx": {}                 # dict, контекст {"ts":float,"Dmax":float}
}

# Решение RA/PEP по запросу ACCESS_REQ
ACCESS_DECISION = {
    "decision": "Permit",     # str, Permit / Deny
    "issued_CT": None,        # CapabilityToken или None
    "reason": {}              # dict, описание причины
}

# Предложение задачи агенту (например, после аукциона)
TASK_OFFER = {
    "task_id": 0,             # int
    "pos": (0,0,0)            # координаты задачи
}

# Ставка на задачу при аукционе
BID = {
    "agent_id": 0,            # int
    "score": 0.0              # float, оценка "желательности" задачи
}

# Присуждение задачи после аукциона
AWARD = {
    "task_id": 0,             # int
    "agent_id": 0             # int
}
