import numpy as np
from typing import Dict, List, Tuple, Optional

def prepare_from_buffers(
    buffers_self: Dict[int, "deque"],
    buffers_neigh: Dict[int, Dict[int, "deque"]],
    agent_id: int,
    feature_keys: List[str],
    window_size: int,
    max_neighbors: int = 8
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """
    Формирует входные данные для CAMGAT из буферов TrustEngine.

    Returns:
        self_feats: (T, F)
        neigh_feats: (T, N, F)
        neigh_mask: (T, N)
        causality_flags: (T, N)
        neigh_ids: list of neighbor IDs (len N)
    """
    # --- последовательность собственного агента ---
    self_seq = list(buffers_self.get(agent_id, []))
    T = window_size
    F = len(feature_keys)
    if len(self_seq) == 0:
        # пустой буфер, создаём нули
        self_feats = np.zeros((T, F), dtype=np.float32)
    else:
        self_feats = np.zeros((T, F), dtype=np.float32)
        start = max(0, len(self_seq) - T)
        for t, obs in enumerate(self_seq[start:]):
            for f_idx, key in enumerate(feature_keys):
                self_feats[t, f_idx] = obs.get(key, 0.0)

    # --- последовательности соседей ---
    neigh_dict = buffers_neigh.get(agent_id, {})
    neigh_ids = sorted(neigh_dict.keys())[:max_neighbors]
    N = len(neigh_ids)
    neigh_feats = np.zeros((T, max_neighbors, F), dtype=np.float32)
    neigh_mask = np.zeros((T, max_neighbors), dtype=np.float32)
    caus_flags = np.zeros((T, max_neighbors), dtype=np.float32)

    for n_idx, nid in enumerate(neigh_ids):
        neigh_seq = list(neigh_dict[nid])
        start = max(0, len(neigh_seq) - T)
        for t, obs in enumerate(neigh_seq[start:]):
            for f_idx, key in enumerate(feature_keys):
                neigh_feats[t, n_idx, f_idx] = obs.get(key, 0.0)
            neigh_mask[t, n_idx] = 1.0  # сосед активен
            # causality_flags пока можно оставить как 0
            caus_flags[t, n_idx] = 0.0

    return self_feats, neigh_feats, neigh_mask, caus_flags, neigh_ids
