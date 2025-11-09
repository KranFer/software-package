# simulation_controller.pyx
# cython: language_level=3
import time
from libc.math cimport fabs
cimport cython
import numpy as np

cdef class SimulationController:
    cdef public list agents                 # список AgentCore
    cdef public object regional_task_mgr    # RegionalTaskManager
    cdef public object trust_engine         # TrustEngine
    cdef public int step
    cdef public int step_window_interval
    cdef public int window_len

    # внутренний счетчик окна
    cdef int window_counter

    # кумулятивные метрики
    cdef public int total_tasks_assigned
    cdef public int total_tasks_completed
    cdef public int total_tasks_returned
    cdef public double cumulative_trust_sum

    def __cinit__(self, list agents, object regional_task_mgr, object trust_engine,
                  int step_window_interval=10, int window_len=15):
        self.agents = agents
        self.regional_task_mgr = regional_task_mgr
        self.trust_engine = trust_engine
        self.step = 0
        self.window_counter = 0
        self.step_window_interval = step_window_interval
        self.window_len = window_len

        self.total_tasks_assigned = 0
        self.total_tasks_completed = 0
        self.total_tasks_returned = 0
        self.cumulative_trust_sum = 0.0

    cpdef void step_simulation(self, object behavior, object physics, double dt=1.0):
        """
        Один шаг симуляции:
        - обновление агентов (движение, текущая задача)
        - злое поведение через AgentCore
        - возврат задач злых агентов по таймауту
        - сбор наблюдений для TrustEngine
        - вызов модели каждые step_window_interval шагов
        - накопление кумулятивных метрик
        - проверка новых задач с cooldown
        """
        cdef int aid, i
        cdef object agent, neighbor_agent, obs_self, obs_neighbors, feats_dict
        cdef object agent_task_windows, batch_self_feats, batch_neigh_feats, batch_neigh_mask
        cdef double prev_trust, new_trust, updated
        cdef list agent_order = []
        cdef double ts = time.time()

        # --- 1. Обновление агентов + злое поведение + движение к задаче ---
        # --- добавляем новые поля в __cinit__ ---
        self.task_metrics = []  # список dict: {"agent_id": int, "task_id": int, "type": "completed"/"returned", "duration": float, "distance": float, "trust": float}

        # --- патч для step_simulation ---
        for agent in self.agents:
            # инициализация cooldown и mal_task_counter
            if not hasattr(agent, "task_search_cooldown"):
                agent.task_search_cooldown = 0
            if not hasattr(agent, "mal_task_counter"):
                agent.mal_task_counter = 0

            # обновление злого поведения
            agent.update_malicious_behavior()

            # возврат задачи злым агентом по таймауту
            if agent.is_malicious and getattr(agent, "current_task", None) is not None:
                agent.mal_task_counter += 1
                if agent.mal_task_counter >= self.regional_task_mgr.mal_task_timeout:
                    task = agent.current_task
                    start_pos = getattr(agent, "task_start_pos", agent.pos)
                    dist = ((agent.pos[0]-start_pos[0])**2 + (agent.pos[1]-start_pos[1])**2 + (agent.pos[2]-start_pos[2])**2)**0.5
                    ts = time.time()
                    self.regional_task_mgr.mark_returned(task.id, agent.agent_id, ts, "malicious_timeout")
                    self.task_metrics.append({
                        "agent_id": agent.agent_id,
                        "task_id": task.id,
                        "type": "returned",
                        "duration": ts - getattr(agent, "task_start_ts", ts),
                        "distance": dist,
                        "trust": agent.trust_score
                    })
                    agent.mal_task_counter = 0
                    # сохраняем current_task для движения к ней до возврата
                    agent.current_task = None

            # движение к текущей задаче
            if getattr(agent, "current_task", None) is not None:
                task = agent.current_task
                if not hasattr(agent, "task_start_ts"):
                    agent.task_start_ts = time.time()
                    agent.task_start_pos = agent.pos

                dx = task.pos[0] - agent.pos[0]
                dy = task.pos[1] - agent.pos[1]
                dz = task.pos[2] - agent.pos[2]
                dist = (dx**2 + dy**2 + dz**2)**0.5

                if dist > 0:
                    speed = min(dist, behavior.max_speed)
                    vx, vy, vz = dx / dist * speed, dy / dist * speed, dz / dist * speed
                else:
                    vx, vy, vz = 0.0, 0.0, 0.0

                behavior.set_target_vel(vx, vy, vz)
                behavior.update_behavior(agent, dt)
                physics.update_motion(agent, dt)

                # если достиг цели
                if dist < 1.0:
                    ts = time.time()
                    self.regional_task_mgr.mark_completed(task.id, ts)
                    self.task_metrics.append({
                        "agent_id": agent.agent_id,
                        "task_id": task.id,
                        "type": "completed",
                        "duration": ts - agent.task_start_ts,
                        "distance": ((agent.pos[0]-agent.task_start_pos[0])**2 +
                                     (agent.pos[1]-agent.task_start_pos[1])**2 +
                                     (agent.pos[2]-agent.task_start_pos[2])**2)**0.5,
                        "trust": agent.trust_score
                    })
                    agent.current_task = None
                    if hasattr(agent, "task_start_ts"):
                        delattr(agent, "task_start_ts")
                    if hasattr(agent, "task_start_pos"):
                        delattr(agent, "task_start_pos")

            # проверка новых задач с cooldown
            if getattr(agent, "current_task", None) is None:
                if agent.task_search_cooldown <= 0:
                    # подготавливаем subject и ctx для PEP или выбора задачи
                    subject = {"id": agent.agent_id, "trust_score": agent.trust_score, "pos": agent.pos, "region_id": agent.region_id}
                    ctx = {"ts": ts, "Dmax": 50.0}
                    task = self.regional_task_mgr.get_best_candidate(subject, ctx)
                    if task is not None:
                        self.regional_task_mgr.mark_taken(task.id, agent.agent_id, ts)
                        agent.current_task = task
                        agent.task_search_cooldown = 0
                    else:
                        agent.task_search_cooldown = 3  # пропускаем 3 шага до следующей проверки
                else:
                    agent.task_search_cooldown -= 1

            # кумулятивная метрика: задачи в работе
            if getattr(agent, "current_task", None) is not None:
                self.total_tasks_assigned += 1

        # --- 2. Сбор наблюдений для TrustEngine ---
        for agent in self.agents:
            aid = agent.agent_id
            obs_self = {"pos": agent.pos, "vel": agent.vel, "acc": agent.acc, "status": agent.status}
            obs_neighbors = {}
            for neighbor_id, neighbor_agent in agent.agents_dict.items():
                if neighbor_id == aid:
                    continue
                obs_neighbors[neighbor_id] = {"pos": neighbor_agent.pos, "vel": neighbor_agent.vel,
                                              "acc": neighbor_agent.acc, "status": neighbor_agent.status}
            self.trust_engine.push_observation(aid, obs_self, obs_neighbors)

        # --- 3. Вызов модели каждые step_window_interval шагов ---
        self.window_counter += 1
        if self.window_counter >= self.step_window_interval:
            self.window_counter = 0

            # подготовка батча
            agent_task_windows = self.regional_task_mgr.get_task_windows(window_len=self.window_len)
            batch_self_feats, batch_neigh_feats, batch_neigh_mask = [], [], []

            for agent in self.agents:
                feats_dict = self.trust_engine._prepare_feats_dict(agent.agent_id)
                batch_self_feats.append(feats_dict["self_features"])
                batch_neigh_feats.append(feats_dict["neighbors_features"])
                batch_neigh_mask.append(feats_dict["neighbor_mask"])
                agent_order.append(agent)

            batch = {
                "self_features": np.stack(batch_self_feats, axis=0),
                "neighbors_features": np.stack(batch_neigh_feats, axis=0),
                "neighbor_mask": np.stack(batch_neigh_mask, axis=0)
            }

            # инференс
            if self.trust_engine.model_loader is not None:
                scores = self.trust_engine.model_loader.infer_batch(batch)
                for i, agent in enumerate(agent_order):
                    new_trust = float(np.mean(scores[i]))
                    prev_trust = float(self.trust_engine.trust_scores.get(agent.agent_id, 0.5))
                    updated = self.trust_engine.alpha * new_trust + (1.0 - self.trust_engine.alpha) * prev_trust
                    agent.trust_score = min(max(updated, 0.0), 1.0)
                    self.trust_engine.trust_scores[agent.agent_id] = agent.trust_score

        self.step += 1

