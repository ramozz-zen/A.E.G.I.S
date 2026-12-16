"""Filtro de estabilidade temporal (Debounce + Votação Deslizante) para LGP.

Elimina falsos positivos durante transições de mão ou gestos ambíguos através
de três camadas de validação com tolerância a micro-ruído de 1 frame:
1. Filtro de velocidade (deteta movimento rápido -> Modo Silencioso).
2. Limiar de confiança calibrado (>= 78%) com histerese quando já validado.
3. Janela deslizante de N frames com consenso maioritário (>= 78% de acordo).
"""

from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum
import time

from config import (
    CONFIDENCE_THRESHOLD,
    LOW_CONFIDENCE_FLOOR,
    MOTION_SPEED_THRESHOLD,
    REPEAT_COOLDOWN_SECONDS,
    STABILITY_WINDOW_FRAMES,
)


class RecognitionStatus(str, Enum):
    """Estados semafóricos do sistema de reconhecimento."""

    IDLE = "IDLE"                # Neutro: sem mão ou em transição (Modo Silencioso)
    STABILIZING = "STABILIZING"  # Âmbar: gesto em formação / a estabilizar
    VALIDATED = "VALIDATED"      # Esmeralda: gesto validado e estável


@dataclass
class StabilizerOutput:
    """Resultado processado para renderização na UI e escrita de texto."""

    status: RecognitionStatus
    display_letter: str        # Letra validada (vazia em IDLE/STABILIZING)
    candidate_letter: str      # Letra candidata atual (para pré-visualização)
    confidence: float          # Confiança suavizada (0.0 a 1.0)
    stability_frames: int      # Progresso acumulado (0..required_frames)
    required_frames: int       # Total de frames necessários (N)
    status_message: str        # Mensagem legível em português correto
    committed_letter: str      # Letra a adicionar à frase neste frame (ou "")


class GestureStabilizer:
    """Máquina de estados com janela deslizante e histerese para letras LGP."""

    def __init__(
        self,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        low_confidence_floor: float = LOW_CONFIDENCE_FLOOR,
        required_frames: int = STABILITY_WINDOW_FRAMES,
        motion_threshold: float = MOTION_SPEED_THRESHOLD,
        repeat_cooldown: float = REPEAT_COOLDOWN_SECONDS,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.low_confidence_floor = low_confidence_floor
        self.required_frames = max(3, required_frames)
        self.motion_threshold = motion_threshold
        self.repeat_cooldown = repeat_cooldown

        self._window: deque[tuple[str, float]] = deque(maxlen=self.required_frames)
        self._locked_letter: str = ""
        self._last_committed_letter: str = ""
        self._last_commit_time: float = 0.0
        self._missed_motion_frames: int = 0

    def reset(self) -> None:
        """Reinicia o buffer temporal (ex.: quando a mão desaparece ou texto é limpo)."""
        self._window.clear()
        self._locked_letter = ""
        self._last_committed_letter = ""
        self._missed_motion_frames = 0

    def update(
        self,
        hand_detected: bool,
        raw_letter: str,
        confidence: float,
        motion_speed: float = 0.0,
    ) -> StabilizerOutput:
        """Processa a previsão de um frame e devolve o estado validado."""
        # 1. Sem mão detetada -> Modo Silencioso
        if not hand_detected:
            self.reset()
            return StabilizerOutput(
                status=RecognitionStatus.IDLE,
                display_letter="",
                candidate_letter="",
                confidence=0.0,
                stability_frames=0,
                required_frames=self.required_frames,
                status_message="A aguardar mão na câmara",
                committed_letter="",
            )

        # 2. Mão em movimento rápido -> Modo Silencioso (tolera 1 pico isolado)
        if motion_speed > self.motion_threshold:
            self._missed_motion_frames += 1
            if self._missed_motion_frames >= 2 or motion_speed > self.motion_threshold * 1.65:
                self._window.clear()
                self._locked_letter = ""
                return StabilizerOutput(
                    status=RecognitionStatus.IDLE,
                    display_letter="",
                    candidate_letter="",
                    confidence=0.0,
                    stability_frames=0,
                    required_frames=self.required_frames,
                    status_message="Mantenha a mão estável",
                    committed_letter="",
                )
        else:
            self._missed_motion_frames = 0

        clean_letter = raw_letter.strip().upper()
        is_valid_symbol = len(clean_letter) == 1 and clean_letter.isalpha()

        # 3. Previsão vazia ou confiança abaixo do mínimo
        if not is_valid_symbol or confidence < self.low_confidence_floor:
            self._window.append(("", 0.0))
            if sum(1 for ch, _ in self._window if ch) == 0:
                self._locked_letter = ""
            return StabilizerOutput(
                status=RecognitionStatus.IDLE,
                display_letter="",
                candidate_letter="",
                confidence=max(0.0, confidence),
                stability_frames=0,
                required_frames=self.required_frames,
                status_message="Posicione um gesto do alfabeto LGP",
                committed_letter="",
            )

        # 4. Regista frame na janela deslizante e analisa consenso maioritário
        self._window.append((clean_letter, confidence))
        valid_votes = [(ch, c) for ch, c in self._window if ch]
        counts = Counter(ch for ch, _ in valid_votes)
        top_letter, top_count = counts.most_common(1)[0]
        top_confs = [c for ch, c in valid_votes if ch == top_letter]
        mean_conf = sum(top_confs) / len(top_confs)

        # Histerese: se já está validada na mesma letra, exige um limiar ligeiramente
        # mais suave para manter o bloqueio sem piscar.
        effective_thresh = (
            self.confidence_threshold - 0.05
            if self._locked_letter == top_letter
            else self.confidence_threshold
        )

        # Se mudou claramente de letra, limpa o bloqueio anterior
        if self._locked_letter and self._locked_letter != top_letter and top_count >= 3:
            self._locked_letter = ""

        # Confiança ainda insuficiente -> Amarelo (ajuste ligeiro)
        if mean_conf < effective_thresh:
            return StabilizerOutput(
                status=RecognitionStatus.STABILIZING,
                display_letter="",
                candidate_letter=top_letter,
                confidence=mean_conf,
                stability_frames=min(top_count, self.required_frames - 1),
                required_frames=self.required_frames,
                status_message="Ajuste ligeiramente a mão",
                committed_letter="",
            )

        # Número mínimo de votos na janela para validar (~80% dos frames)
        needed_votes = max(3, int(round(self.required_frames * 0.80)))
        if top_count < needed_votes:
            return StabilizerOutput(
                status=RecognitionStatus.STABILIZING,
                display_letter="",
                candidate_letter=top_letter,
                confidence=mean_conf,
                stability_frames=top_count,
                required_frames=needed_votes,
                status_message=f"A confirmar «{top_letter}»...",
                committed_letter="",
            )

        # 5. Gesto VALIDADO!
        self._locked_letter = top_letter
        now = time.monotonic()
        committed = ""
        can_repeat_same = (now - self._last_commit_time) >= self.repeat_cooldown
        if top_letter != self._last_committed_letter or can_repeat_same:
            committed = top_letter
            self._last_committed_letter = top_letter
            self._last_commit_time = now

        return StabilizerOutput(
            status=RecognitionStatus.VALIDATED,
            display_letter=top_letter,
            candidate_letter=top_letter,
            confidence=mean_conf,
            stability_frames=needed_votes,
            required_frames=needed_votes,
            status_message=f"Letra validada: {top_letter}",
            committed_letter=committed,
        )
