import numpy as np
from typing import Dict, List, Any


def encode_status(status: Any) -> float:
    """Простейшее кодирование статуса в число (можно заменить на embedding)."""
    return float(hash(status) % 10)


class FeatureExtractor:
    """
    Формирует признаки для CAMGAT из буферов агента и соседей.
    """

    def __init__(self, feature_keys: List[str], window_size: int,
                 max_neighbors: int = 8, in_dim: int = 10):
        self.feature_keys = feature_keys
        self.window_size = window_size
        self.max_neighbors = max_neighbors
        self.in_dim = in_dim

    def extract_features(self,
                         agent_id: int,
                         buffers_self: Dict[int, list],
                         buffers_neigh: Dict[int, Dict[int, list]]) -> Dict[str, np.ndarray]:
        """
        Формирует окно признаков для одного агента в формате CAMGAT.
        """
        buf_self = buffers_self.get(agent_id, [])
        buf_neigh = buffers_neigh.get(agent_id, {})

        T = min(len(buf_self), self.window_size)
        N = self.max_neighbors
        D = self.in_dim

        self_feats = np.zeros((T, D), dtype=np.float32)
        neigh_feats = np.zeros((T, N, D), dtype=np.float32)
        neigh_mask = np.zeros((T, N), dtype=bool)

        for t in range(T):
            obs_self = buf_self[-T + t]  # последние T шагов
            self_feats[t, :] = np.concatenate([
                np.array(obs_self["acceleration"], dtype=np.float32),
                np.array(obs_self["position"], dtype=np.float32),
                np.array([encode_status(obs_self["status"])], dtype=np.float32),
                np.array(obs_self["velocity"], dtype=np.float32),
            ])

            # соседи в тот же момент времени
            neigh_dict = {nid: buf[-T + t] for nid, buf in buf_neigh.items() if len(buf) >= T}
            for n_idx, (nid, n_obs) in enumerate(neigh_dict.items()):
                if n_idx >= N:
                    break
                neigh_feats[t, n_idx, :] = np.concatenate([
                    np.array(n_obs["acceleration"], dtype=np.float32),
                    np.array(n_obs["position"], dtype=np.float32),
                    np.array([encode_status(n_obs["status"])], dtype=np.float32),
                    np.array(n_obs["velocity"], dtype=np.float32),
                ])
                neigh_mask[t, n_idx] = True

        return {
            "self_features": self_feats,         # (T, D)
            "neighbors_features": neigh_feats,   # (T, N, D)
            "neighbor_mask": neigh_mask,         # (T, N)
            "causality_flags": np.zeros((N,), dtype=np.bool_),  # можно оставить пустыми
        }

    @staticmethod
    def extract_features_all(buffers_self: Dict[int, list],
                             buffers_neigh: Dict[int, Dict[int, list]],
                             feature_keys: List[str],
                             window_size: int,
                             max_neighbors: int = 8,
                             in_dim: int = 10) -> Dict[int, Dict[str, np.ndarray]]:
        """
        Собирает признаки для всех агентов сразу.
        """
        features = {}
        extractor = FeatureExtractor(feature_keys=feature_keys,
                                     window_size=window_size,
                                     max_neighbors=max_neighbors,
                                     in_dim=in_dim)
        for agent_id in buffers_self.keys():
            features[agent_id] = extractor.extract_features(agent_id, buffers_self, buffers_neigh)
        return features
