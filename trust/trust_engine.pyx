# cython: language_level=3
import numpy as np
cimport numpy as np
from collections import deque

cdef inline float _sigmoid(float x):
    return 1.0 / (1.0 + np.exp(-x))

cdef float encode_status(object status):
    if status is None:
        return 0.0
    if status is True or status == 1:
        return 1.0
    if status is False or status == 0:
        return 0.0
    try:
        return float(status)
    except Exception:
        return 0.0

cdef class TrustEngine:
    __slots__ = ("agents_buffers", "trust_scores", "window_size",
                 "max_neighbors", "in_dim", "model_loader", "alpha",
                 "task_windows", "pmal_history", "_violation")

    cdef public dict agents_buffers
    cdef public dict trust_scores
    cdef public int window_size
    cdef public int max_neighbors
    cdef public int in_dim
    cdef public object model_loader
    cdef public double alpha
    cdef public dict task_windows
    cdef public dict pmal_history   # история вероятности mal для агентов
    cdef public dict _violation

    def __cinit__(self, int window_size=15, int max_neighbors=8, int in_dim=10, object model_loader=None):
        self.agents_buffers = {}
        self.trust_scores = {}
        self.window_size = window_size
        self.max_neighbors = max_neighbors
        self.in_dim = in_dim
        self.model_loader = model_loader
        self.alpha = 0.25
        self.task_windows = {}
        self.pmal_history = {}
        self._violation = {}

    cpdef void register_agent(self, int agent_id, double trust_score=0.5):
        self.trust_scores[agent_id] = trust_score
        self.agents_buffers[agent_id] = []
        self.task_windows[agent_id] = []
        self.pmal_history[agent_id] = deque(maxlen=20)  # окно истории p_mal

    cpdef double get_trust(self, int agent_id):
        return self.trust_scores.get(agent_id, 0.5)

    cpdef void push_observation(self, int agent_id, dict obs_self, dict obs_neighbors, list task_events=None):
        """Только складываем фичи в буфер, инференс НЕ вызываем"""
        if agent_id not in self.agents_buffers:
            self.agents_buffers[agent_id] = []
        if agent_id not in self.task_windows:
            self.task_windows[agent_id] = []
        if agent_id not in self.pmal_history:
            self.pmal_history[agent_id] = deque(maxlen=20)

        feats_self = np.concatenate([
            np.array(obs_self["acc"], dtype=np.float32),
            np.array(obs_self["pos"], dtype=np.float32),
            np.array([encode_status(obs_self.get("status", 0))], dtype=np.float32),
            np.array(obs_self["vel"], dtype=np.float32)
        ]).astype(np.float32)

        N = self.max_neighbors
        neigh_feats = np.zeros((N, self.in_dim), dtype=np.float32)
        neigh_mask = np.zeros(N, dtype=np.bool_)
        for n_idx, (nid, n_obs) in enumerate(obs_neighbors.items()):
            if n_idx >= N:
                break
            feats_n = np.concatenate([
                np.array(n_obs["acc"], dtype=np.float32),
                np.array(n_obs["pos"], dtype=np.float32),
                np.array([encode_status(n_obs.get("status", 0))], dtype=np.float32),
                np.array(n_obs["vel"], dtype=np.float32)
            ]).astype(np.float32)
            neigh_feats[n_idx, :] = feats_n
            neigh_mask[n_idx] = True

        self.agents_buffers[agent_id].append((feats_self, neigh_feats, neigh_mask))
        if len(self.agents_buffers[agent_id]) > self.window_size:
            self.agents_buffers[agent_id] = self.agents_buffers[agent_id][-self.window_size:]

        if task_events is not None:
            self.task_windows[agent_id].extend(task_events)
            if len(self.task_windows[agent_id]) > self.window_size:
                self.task_windows[agent_id] = self.task_windows[agent_id][-self.window_size:]

    cpdef void step(self, int global_step, int update_interval):
        """Раз в update_interval вызываем инференс пакетно по всем агентам"""
        if self.model_loader is None:
            return
        if global_step % update_interval != 0:
            return

        # собираем всех готовых агентов в батч
        agent_ids = [aid for aid, buf in self.agents_buffers.items() if len(buf) >= self.window_size]
        if not agent_ids:
            return

        feats_batch = self._prepare_feats_dict_batch(agent_ids)
        scores_batch = self.model_loader.infer_batch(feats_batch)

        for idx, agent_id in enumerate(agent_ids):
            score = scores_batch[idx]
            self._update_trust(agent_id, score)

    cdef dict _prepare_feats_dict_batch(self, list agent_ids):
        B = len(agent_ids)
        T = self.window_size
        N = self.max_neighbors
        D = self.in_dim
        self_feats = np.zeros((B, T, D), dtype=np.float32)
        neigh_feats = np.zeros((B, T, N, D), dtype=np.float32)
        neigh_mask = np.zeros((B, T, N), dtype=np.bool_)

        for b_idx, agent_id in enumerate(agent_ids):
            buf = self.agents_buffers[agent_id][-T:]
            for t, (f_self, f_neigh, mask) in enumerate(buf):
                self_feats[b_idx, t, :] = f_self
                neigh_feats[b_idx, t, :, :] = f_neigh
                neigh_mask[b_idx, t, :] = mask

        return {
            "self_features": self_feats,
            "neighbors_features": neigh_feats,
            "neighbor_mask": neigh_mask,
            "causality_flags": np.zeros((B, T, N), dtype=np.bool_)
        }

    cdef void _update_trust(self, int agent_id, object scores):
        cdef double p_mal = self._to_p_malicious(scores)

        # история p_mal
        self.pmal_history[agent_id].append(p_mal)
        vals = list(self.pmal_history[agent_id])
        cdef double avg_pmal = float(np.mean(vals))
        cdef int high_count = sum(1 for v in vals if v > 0.6)
        if high_count > len(vals) // 2:
            avg_pmal = min(1.0, avg_pmal + 0.2)

        cdef double violation = self._violation.get(agent_id, 0.0)
        if p_mal > 0.6:
            violation += 0.1
        else:
            violation *= 0.995
        violation = min(max(violation, 0.0), 1.0)
        self._violation[agent_id] = violation

        cdef double base_trust = 1.0 - avg_pmal - 0.7 * violation
        base_trust += 0.2
        base_trust = min(max(base_trust, 0.0), 1.0)

        cdef double prev_trust = self.trust_scores.get(agent_id, 0.5)
        cdef double alpha
        if base_trust < prev_trust:
            alpha = 0.6
        else:
            alpha = max(0.02 * (1.0 - violation), 0.005)

        cdef double penalty = 0.0
        for t in self.task_windows.get(agent_id, []):
            if isinstance(t, dict):
                act = t.get("action", "")
                if isinstance(act, str) and (act.startswith("RETURN") or act == "TIMEOUT"):
                    penalty += 0.05
        penalty = min(penalty, 0.3)

        cdef double updated = alpha * base_trust + (1.0 - alpha) * prev_trust - penalty
        ceiling = 1.0 - 0.7 * violation
        updated = min(max(updated, 0.0), ceiling)

        self.trust_scores[agent_id] = updated

    cdef double _to_p_malicious(self, object scores):
        arr = np.asarray(scores)
        if arr.ndim == 0:
            val = float(arr)
            if val < 0.0 or val > 1.0:
                return _sigmoid(val)
            return min(max(val, 0.0), 1.0)

        flat = arr.reshape(-1, arr.shape[-1]) if arr.ndim > 1 else arr.reshape(-1, 1)
        C = flat.shape[1]
        if C == 1:
            vals = flat[:, 0]
            if (np.abs(vals) > 1.0).mean() > 0.2:
                vals = 1.0 / (1.0 + np.exp(-vals))
            vals = np.clip(vals, 0.0, 1.0)
            return float(vals.mean())
        if C == 2:
            p_mal = np.clip(flat[:, 1], 0.0, 1.0)
            if (np.abs(p_mal) > 1.0).mean() > 0.2:
                p_mal = 1.0 / (1.0 + np.exp(-p_mal))
            return float(p_mal.mean())
        vals = flat[:, -1]
        if (np.abs(vals) > 1.0).mean() > 0.2:
            vals = 1.0 / (1.0 + np.exp(-vals))
        vals = np.clip(vals, 0.0, 1.0)
        return float(vals.mean())
