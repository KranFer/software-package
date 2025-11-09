# cython: language_level=3
from libc.math cimport fmax, fmin
from libc.stdlib cimport rand, RAND_MAX
import time
from collections import deque

cdef class AgentCore:
    cdef public int agent_id
    cdef public bytes did
    cdef public str role
    cdef public int region_id
    cdef public dict ct_cache
    cdef public object trust_engine
    cdef public tuple pos
    cdef public tuple vel
    cdef public tuple acc
    cdef public str status
    cdef public list inbox
    cdef public double trust_score
    cdef public bint is_malicious
    cdef public str malicious_type
    cdef public double malicious_level
    cdef public double drop_task_prob
    cdef public double jam_rate_hz
    cdef public tuple fake_offset
    cdef public double last_broadcast_ts
    cdef public int mal_task_counter
    cdef public object current_task
    cdef public double distance_traveled



    cdef public int broadcast_interval
    cdef public int step_counter
    cdef public object step_buffer   # deque

    agents_dict = {}

    def __cinit__(self, int agent_id, bytes did, str role, int region_id,
                  object trust_engine, bint is_malicious=False,
                  str malicious_type="none", double malicious_level=0.5,
                  str status="free", int broadcast_interval=10):
        self.agent_id = agent_id
        self.did = did
        self.role = role
        self.region_id = region_id
        self.ct_cache = {}
        self.trust_engine = trust_engine
        self.pos = (0.0, 0.0, 0.0)
        self.vel = (0.0, 0.0, 0.0)
        self.acc = (0.0, 0.0, 0.0)
        self.status = status
        self.inbox = []
        self.step_counter = 0
        self.broadcast_interval = broadcast_interval
        self.last_broadcast_ts = 0.0
        self.step_buffer = deque(maxlen=50)
        self.distance_traveled = 0.0


        # дефолтные значения для поведения
        self.is_malicious = False
        self.malicious_type = "none"
        self.malicious_level = 0.0
        self.drop_task_prob = 0.0
        self.jam_rate_hz = 0.0
        self.fake_offset = (0.0, 0.0, 0.0)

        self.set_malicious(is_malicious, malicious_type, malicious_level)

        AgentCore.agents_dict[agent_id] = self
        self.trust_score = 0.5
        if hasattr(trust_engine, "register_agent"):
            trust_engine.register_agent(agent_id, self.trust_score)

    cpdef void update_status(self, str new_status):
        self.status = new_status

    cpdef void update_malicious_behavior(self):
        if not self.is_malicious:
            return

        cdef double base_speed = 5.0
        cdef double noise_factor = 0.5 + 0.5 * self.malicious_level
        cdef double dx = (rand()/RAND_MAX - 0.5) * base_speed * noise_factor
        cdef double dy = (rand()/RAND_MAX - 0.5) * base_speed * noise_factor
        cdef double dz = 0.0

        cdef double new_x = fmax(0.0, fmin(1000.0, self.pos[0] + dx))
        cdef double new_y = fmax(0.0, fmin(1000.0, self.pos[1] + dy))
        self.pos = (new_x, new_y, self.pos[2])

        if self.malicious_type in ["fake_data", "drop_tasks"]:
            self.status = "in_progress" if rand()/RAND_MAX < 0.6 else "busy"
        elif self.malicious_type == "fake_signature":
            self.status = "busy"

        self.vel = (dx * 0.2, dy * 0.2, dz)
        self.acc = (dx * 0.1, dy * 0.1, dz)

    cpdef object get_broadcast_data(self):
        self.update_malicious_behavior()
        self.step_counter += 1

        if self.step_counter % self.broadcast_interval != 0:
            return None

        cdef double now = time.time()
        payload = {
            "id": self.agent_id,
            "pos": self.pos,
            "vel": self.vel,
            "acc": self.acc,
            "status": self.status,
            "ts": now,
            "signature": b""
        }

        if self.is_malicious and self.malicious_type == "fake_signature":
            payload["signature"] = b"FAKE_SIG"

        self.last_broadcast_ts = now
        self.step_buffer.append({
            "ts": now,
            "pos": self.pos,
            "vel": self.vel,
            "acc": self.acc,
            "status": self.status
        })

        return payload

    cpdef bint maybe_return_task(self):
        return self.is_malicious and self.malicious_type == "drop_tasks" and (rand()/RAND_MAX < self.drop_task_prob)

    cpdef void set_malicious(self, bint is_malicious,
                             str malicious_type="none",
                             double malicious_level=0.5):
        self.is_malicious = is_malicious
        self.malicious_type = malicious_type
        self.malicious_level = fmax(0.0, fmin(1.0, malicious_level))
        self.drop_task_prob = 0.02 + 0.28 * self.malicious_level
        self.jam_rate_hz = 10.0 * self.malicious_level
        self.fake_offset = (50.0 * self.malicious_level,
                            50.0 * self.malicious_level,
                            0.0)
