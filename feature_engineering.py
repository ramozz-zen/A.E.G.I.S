"""Engenharia de atributos (Feature Engineering) e suavização temporal para LGP.

Garante invariância à translação (posição na imagem) e à escala (distância
à câmara), PRESERVANDO integralmente a orientação espacial 2D/3D da palma e
dos dedos — requisito crítico na LGP para distinguir letras com geometria
semelhante mas direções distintas (ex.: A horizontal vs. B para cima vs. Q para
baixo; M/N para baixo vs. U/V/W para cima; D inclinado vs. J vertical).
"""

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class SmoothLandmark:
    """Landmark suavizado compatível com a interface `.x`, `.y`, `.z` do MediaPipe."""

    x: float
    y: float
    z: float


class LandmarkSmoother:
    """Filtro adaptativo EMA para eliminar micro-tremor dos landmarks sem atraso.

    Quando a mão está quase parada, aplica suavização mais forte para estabilizar
    ângulos e esqueleto; quando a mão se move rapidamente, aumenta o peso do
    frame atual para evitar arrasto visual.
    """

    def __init__(self, min_alpha: float = 0.38, max_alpha: float = 0.85) -> None:
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self._state: np.ndarray | None = None

    def reset(self) -> None:
        self._state = None

    def smooth(self, hand_landmarks) -> list[SmoothLandmark]:
        curr = np.array(
            [[lm.x, lm.y, getattr(lm, "z", 0.0)] for lm in hand_landmarks],
            dtype=np.float32,
        )
        if self._state is None or self._state.shape != curr.shape:
            self._state = curr
        else:
            palm_scale = max(float(np.linalg.norm(curr[9, :2] - curr[0, :2])), 1e-4)
            delta = float(np.linalg.norm(curr[:, :2] - self._state[:, :2], axis=1).mean())
            norm_move = delta / palm_scale
            # Quanto maior o movimento, mais responsivo (alpha -> max_alpha)
            t = min(1.0, max(0.0, (norm_move - 0.015) / 0.14))
            alpha = self.min_alpha + t * (self.max_alpha - self.min_alpha)
            self._state = alpha * curr + (1.0 - alpha) * self._state

        return [
            SmoothLandmark(float(p[0]), float(p[1]), float(p[2]))
            for p in self._state
        ]


def extract_landmark_features(
    hand_landmarks,
    include_orientation_descriptors: bool = True,
) -> np.ndarray:
    """Extrai vetor normalizado dos 21 landmarks preservando a orientação espacial.

    Args:
        hand_landmarks: Sequência de 21 landmarks MediaPipe (com atributos x, y, z).
        include_orientation_descriptors: Se True, acrescenta 12 descritores
            explícitos de direção e orientação da palma e do indicador (total 75).
            Se False, devolve apenas as 63 coordenadas normalizadas (21 x 3).

    Returns:
        Vetor 1D float32 pronto para inferência em modelos Scikit-learn / Keras.
    """
    coords = np.array(
        [[lm.x, lm.y, getattr(lm, "z", 0.0)] for lm in hand_landmarks],
        dtype=np.float32,
    )

    # 1. Translação: centrar o sistema de coordenadas no pulso (landmark 0)
    wrist = coords[0]
    centered = coords - wrist

    # 2. Escala: normalizar pelo comprimento da palma (pulso 0 -> base do médio 9)
    palm_size = float(np.linalg.norm(centered[9]))
    scale = max(palm_size, 1e-6)
    normalized_coords = centered / scale

    base_features = normalized_coords.flatten()  # 63 features (21 * 3)
    if not include_orientation_descriptors:
        return base_features

    # 3. Descritores explícitos de orientação espacial (12 features)
    palm_vec = normalized_coords[9]
    palm_dir = palm_vec / max(float(np.linalg.norm(palm_vec)), 1e-6)

    across_vec = normalized_coords[17] - normalized_coords[5]
    across_dir = across_vec / max(float(np.linalg.norm(across_vec)), 1e-6)

    index_vec = normalized_coords[8] - normalized_coords[5]
    index_dir = index_vec / max(float(np.linalg.norm(index_vec)), 1e-6)

    palm_angle = math.atan2(float(palm_dir[1]), float(palm_dir[0]))

    palm_normal = np.cross(palm_dir, across_dir)
    palm_normal_z = float(palm_normal[2])

    orientation_features = np.array(
        [
            palm_dir[0], palm_dir[1], palm_dir[2],
            across_dir[0], across_dir[1], across_dir[2],
            index_dir[0], index_dir[1], index_dir[2],
            math.cos(palm_angle), math.sin(palm_angle),
            palm_normal_z,
        ],
        dtype=np.float32,
    )

    return np.concatenate([base_features, orientation_features])


def compute_hand_motion_speed(
    prev_coords: np.ndarray | None,
    curr_landmarks,
    aspect_ratio: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Calcula a velocidade média normalizada dos landmarks entre dois frames.

    Corrige opcionalmente o `aspect_ratio` para que movimentos horizontais e
    verticais tenham exatamente o mesmo peso em câmaras 16:9.
    """
    ar = max(aspect_ratio, 0.25)
    curr_coords = np.array(
        [[lm.x * ar, lm.y] for lm in curr_landmarks],
        dtype=np.float32,
    )
    if prev_coords is None or prev_coords.shape != curr_coords.shape:
        return 0.0, curr_coords

    palm_scale = max(float(np.linalg.norm(curr_coords[9] - curr_coords[0])), 1e-4)
    displacement = np.linalg.norm(curr_coords - prev_coords, axis=1).mean()
    normalized_speed = float(displacement / palm_scale)
    return normalized_speed, curr_coords
