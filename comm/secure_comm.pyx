from .crypto_utils import sign, verify, generate_nonce, check_timestamp
from .utils import monotonic_time
from copy import deepcopy

cdef class SecureComm:
    cdef dict attested_neighbors         # agent_id -> {neighbor_id: ts_ok}
    cdef object trust_engine
    cdef double min_trust_neighbor
    cdef dict _neighbors_index           # agent_id -> list of neighbor dicts (агенты в зоне)

    def __cinit__(self, trust_engine, double min_trust_neighbor=0.5):
        self.attested_neighbors = {}
        self.trust_engine = trust_engine
        self.min_trust_neighbor = min_trust_neighbor
        self._neighbors_index = {}

    cpdef void neighbor_attestation(self, list agents):
        """
        Выполняет аттестацию: соседи считаются аттестованными, если trust >= min_trust_neighbor.
        agents: list of dict {"id":int, "pos":(x,y,z),"trust_score":float}
        """
        cdef int a_id, nb_id
        cdef double ts = monotonic_time()
        for agent in agents:
            a_id = agent["id"]
            if a_id not in self.attested_neighbors:
                self.attested_neighbors[a_id] = {}
            for nb in self._neighbors_index.get(a_id, []):
                nb_id = nb["id"]
                if self.trust_engine.get_trust(nb_id) >= self.min_trust_neighbor:
                    self.attested_neighbors[a_id][nb_id] = ts

    cpdef list get_trusted_neighbors(self, int agent_id, double min_trust):
        """
        Возвращает список доверенных соседей.
        Формат элемента: {"id":int, "pos":(x,y,z), "trust_score":float, "inbox":list}
        """
        cdef list res = []
        cdef dict nb_map = self.attested_neighbors.get(agent_id, {})
        cdef object nb
        for nb in self._neighbors_index.get(agent_id, []):
            if nb["id"] in nb_map and self.trust_engine.get_trust(nb["id"]) >= min_trust:
                res.append(nb)
        return res

    cpdef void broadcast(self, int agent_id, dict msg, bytes sk=None):
        """
        Распространяет сообщение среди доверенных соседей.
        Если sk указан, подписывает сообщение.
        msg: dict {"type":str, "task_id":int, "payload":...}
        """
        trusted = self.get_trusted_neighbors(agent_id, self.min_trust_neighbor)
        ts = monotonic_time()
        msg_copy = deepcopy(msg)
        msg_copy["ts"] = ts
        msg_copy["nonce"] = generate_nonce()
        if sk is not None:
            msg_bytes = str(msg_copy).encode("utf-8")
            msg_copy["sig"] = sign(msg_bytes, sk)

        for nb in trusted:
            if "inbox" not in nb:
                nb["inbox"] = []
            nb["inbox"].append({"from": agent_id, "msg": deepcopy(msg_copy)})

    cpdef bint verify_message(self, dict msg, bytes pk):
        """
        Проверяет подпись и timestamp сообщения
        """
        if "sig" not in msg or "ts" not in msg:
            return False
        sig = msg.pop("sig")
        ts = msg["ts"]
        if not check_timestamp(ts, monotonic_time()):
            return False
        msg_bytes = str(msg).encode("utf-8")
        return verify(msg_bytes, sig, pk)
