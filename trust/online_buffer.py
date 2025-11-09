from collections import deque
from typing import Dict, List, Any
import numpy as np

class OnlineAgentBuffer:
    def __init__(self, window_size: int = 15, max_neighbors: int = 8):
        self.window_size = window_size
        self.max_neighbors = max_neighbors
        self.self_buffers: Dict[int, deque] = {}
        self.neighbor_buffers: Dict[int, Dict[int, deque]] = {}

    def push_self(self, agent_id: int, obs: dict):
        if agent_id not in self.self_buffers:
            self.self_buffers[agent_id] = deque(maxlen=self.window_size)
        self.self_buffers[agent_id].append(obs)

    def push_neighbor(self, agent_id: int, neighbor_id: int, obs: dict):
        if agent_id not in self.neighbor_buffers:
            self.neighbor_buffers[agent_id] = {}
        if neighbor_id not in self.neighbor_buffers[agent_id]:
            self.neighbor_buffers[agent_id][neighbor_id] = deque(maxlen=self.window_size)
        self.neighbor_buffers[agent_id][neighbor_id].append(obs)

    def get_self_window(self, agent_id: int):
        return list(self.self_buffers.get(agent_id, []))

    def get_neighbor_window(self, agent_id: int, neighbor_id: int):
        if agent_id in self.neighbor_buffers and neighbor_id in self.neighbor_buffers[agent_id]:
            return list(self.neighbor_buffers[agent_id][neighbor_id])
        return []

    # ---------- построение признаков ----------
    def build_features(self, agent_id: int) -> Dict[str, np.ndarray]:
        """
        Формирует окно (self_feats, neigh_feats, neigh_mask) для одного агента.
        """
        buf_self = self.get_self_window(agent_id)
        buf_neigh = self.neighbor_buffers.get(agent_id, {})

        T = len(buf_self)
        N = self.max_neighbors
        D = 10  # [acc(3) + pos(3) + status(1) + vel(3)]

        self_feats = np.zeros((T, D), dtype=np.float32)
        neigh_feats = np.zeros((T, N, D), dtype=np.float32)
        neigh_mask = np.zeros((T, N), dtype=bool)

        for t, obs_self in enumerate(buf_self):
            self_feats[t] = np.concatenate([
                np.array(obs_self["acceleration"], dtype=np.float32),
                np.array(obs_self["position"], dtype=np.float32),
                np.array([float(hash(obs_self["status"]) % 10)], dtype=np.float32),
                np.array(obs_self["velocity"], dtype=np.float32),
            ])

            for n_idx, (nid, n_buf) in enumerate(buf_neigh.items()):
                if n_idx >= N or len(n_buf) <= t:
                    continue
                n_obs = n_buf[-T + t]  # синхронное наблюдение
                neigh_feats[t, n_idx] = np.concatenate([
                    np.array(n_obs["acceleration"], dtype=np.float32),
                    np.array(n_obs["position"], dtype=np.float32),
                    np.array([float(hash(n_obs["status"]) % 10)], dtype=np.float32),
                    np.array(n_obs["velocity"], dtype=np.float32),
                ])
                neigh_mask[t, n_idx] = True

        return {
            "self_features": self_feats,         # (T, D)
            "neighbors_features": neigh_feats,   # (T, N, D)
            "neighbor_mask": neigh_mask,         # (T, N)
            "causality_flags": np.zeros((T, N), dtype=bool),  # пока заглушка
        }

    def build_batch(self, agent_ids: List[int]) -> Dict[str, np.ndarray]:
        """
        Собирает батч сразу для нескольких агентов.
        Возвращает:
            {
                "self_features": (B, T, D),
                "neighbors_features": (B, T, N, D),
                "neighbor_mask": (B, T, N),
                "causality_flags": (B, T, N)
            }
        """
        all_self, all_neigh, all_mask, all_caus = [], [], [], []

        for aid in agent_ids:
            feats = self.build_features(aid)
            all_self.append(feats["self_features"])
            all_neigh.append(feats["neighbors_features"])
            all_mask.append(feats["neighbor_mask"])
            all_caus.append(feats["causality_flags"])

        return {
            "self_features": np.stack(all_self),         # (B, T, D)
            "neighbors_features": np.stack(all_neigh),   # (B, T, N, D)
            "neighbor_mask": np.stack(all_mask),         # (B, T, N)
            "causality_flags": np.stack(all_caus),       # (B, T, N)
        }
