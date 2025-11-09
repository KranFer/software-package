from libc.math cimport fabs
cimport cython

cdef class TaskRecord:
    cdef public int id
    cdef public tuple pos
    cdef public double sensitivity
    cdef public double trust_required
    cdef public double deadline
    cdef public object assigned
    cdef public str status
    cdef list history

    def __cinit__(self, int id, tuple pos, double sensitivity=0.0,
                  double trust_required=0.0, double deadline=0.0):
        self.id = id
        self.pos = pos
        self.sensitivity = sensitivity
        self.trust_required = trust_required
        self.deadline = deadline
        self.assigned = None
        self.status = "pending"
        self.history = []

    cpdef void add_history(self, double ts, int agent_id, str action):
        self.history.append({"ts": ts, "agent_id": agent_id, "action": action})


cdef class RegionalTaskManager:
    cdef public dict tasks
    cdef public double overload_threshold
    cdef public int mal_task_timeout

    def __cinit__(self):
        self.tasks = {}
        self.overload_threshold = 10.0
        self.mal_task_timeout = 50  # default таймаут для злых агентов

    cpdef void add_task(self, TaskRecord task):
        self.tasks[task.id] = task

    cpdef list all_tasks(self):
        return list(self.tasks.values())

    cpdef TaskRecord get_task_by_id(self, int task_id):
        return self.tasks.get(task_id, None)

    cpdef bint has_pending(self):
        cdef TaskRecord t
        for t in self.tasks.values():
            if t.status in ("pending", "assigned", "in_progress"):
                return True
        return False

    cpdef TaskRecord get_best_candidate(self, dict subject, dict ctx):
        """
        Выбор лучшей задачи для агента на основе позиции, доверия и чувствительности.
        """
        cdef double best_score = 1e18
        cdef TaskRecord best_task = None
        cdef double dist, score, ts, sx, sy, s_trust
        cdef TaskRecord t

        ts = float(ctx["ts"])
        sx = float(subject["pos"][0])
        sy = float(subject["pos"][1])
        s_trust = float(subject["trust_score"])

        for t in self.tasks.values():
            if t.status != "pending":
                continue
            if s_trust < t.trust_required:
                continue
            dist = fabs(sx - t.pos[0]) + fabs(sy - t.pos[1])
            score = dist + max(0.0, t.deadline - ts) * 0.1 - t.sensitivity * 0.05
            if score < best_score:
                best_score = score
                best_task = t
        return best_task

    cpdef TaskRecord assign_next_task(self, dict subject, dict ctx, int cooldown_steps=3):
        """
        Присвоение следующей задачи агенту с учетом cooldown.
        subject должен содержать:
            - agent_id
            - trust_score
            - pos
            - task_search_cooldown (если нет, создаем)
        """
        cdef int agent_id = subject["agent_id"]
        if "task_search_cooldown" not in subject:
            subject["task_search_cooldown"] = 0

        # Если на cooldown, возвращаем None и ставим skip_audit
        if subject["task_search_cooldown"] > 0:
            subject["task_search_cooldown"] -= 1
            ctx["skip_audit"] = True
            return None

        # Ищем лучшую задачу
        task = self.get_best_candidate(subject, ctx)
        if task is None:
            subject["task_search_cooldown"] = cooldown_steps  # ставим паузу
            ctx["skip_audit"] = True
            return None

        # Назначаем задачу сразу
        self.mark_taken(task.id, agent_id, ctx["ts"])
        return task


    cpdef void mark_taken(self, int task_id, int agent_id, double ts):
        cdef TaskRecord t = self.tasks.get(task_id)
        if t is not None:
            t.assigned = agent_id
            t.status = "assigned"
            t.add_history(ts, agent_id, "TAKE_TASK")

    cpdef void mark_in_progress(self, int task_id, double ts):
        cdef TaskRecord t = self.tasks.get(task_id)
        if t is not None and t.assigned is not None:
            t.status = "in_progress"
            t.add_history(ts, t.assigned, "START_TASK")

    cpdef void mark_completed(self, int task_id, double ts):
        cdef TaskRecord t = self.tasks.get(task_id)
        if t is not None:
            t.status = "completed"
            t.add_history(ts, t.assigned, "COMPLETE_TASK")
            t.assigned = None

    cpdef void mark_timeout(self, int task_id, double ts):
        cdef TaskRecord t = self.tasks.get(task_id)
        if t is not None:
            t.status = "timeout"
            t.add_history(ts, t.assigned, "TIMEOUT")
            t.assigned = None

    cpdef void mark_returned(self, int task_id, int agent_id, double ts, str reason):
        cdef TaskRecord t = self.tasks.get(task_id)
        if t is not None:
            t.assigned = None
            t.status = "pending"
            t.add_history(ts, agent_id, "RETURN_TASK:" + reason)

    cpdef bint overloaded(self):
        cdef int count_pending = 0
        cdef TaskRecord t
        for t in self.tasks.values():
            if t.status == "pending":
                count_pending += 1
        return count_pending > self.overload_threshold
