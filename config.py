"""Configurações globais do tradutor de Alfabeto Manual da LGP.

Centraliza parâmetros de câmara HD widescreen, limiares de precisão,
filtro temporal, caminhos de modelos, grelha da tabela LGP e paleta visual
moderna para a interface flutuante sobre a câmara (Camera-First HUD).
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
ALPHABET_IMAGE_PATH = ASSETS_DIR / "lgp_alphabet.jpg"

JOBLIB_MODEL_PATH = BASE_DIR / "lgp_model.joblib"
LGP_TASK_MODEL_PATH = BASE_DIR / "lgp_gesture_recognizer.task"
DEFAULT_TASK_MODEL_PATH = BASE_DIR / "gesture_recognizer.task"

# Câmara e janela (100% focada na câmara em 16:9 HD, sem barra lateral pesada)
CAMERA_INDEX = 0
WINDOW_TITLE = "Tradutor LGP — Alfabeto Manual Português"
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
CAMERA_CAPTURE_WIDTH = 1280
CAMERA_CAPTURE_HEIGHT = 720

# Parâmetros de MediaPipe Hand/Gesture Recognizer
NUM_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.65
MIN_PRESENCE_CONFIDENCE = 0.55
MIN_TRACKING_CONFIDENCE = 0.55

# ==============================================================================
# RIGOR E ESTABILIZAÇÃO TEMPORAL (MODO SILENCIOSO)
# ==============================================================================
# Limiar mínimo de confiança para validar a letra (78%)
CONFIDENCE_THRESHOLD = 0.78

# Limiar mínimo para feedback visual de gesto em formação (anel âmbar)
LOW_CONFIDENCE_FLOOR = 0.48

# Janela temporal de frames consistentes para confirmar a letra (~0.3s a 30fps)
STABILITY_WINDOW_FRAMES = 9

# Velocidade máxima normalizada entre frames para considerar a mão estável.
MOTION_SPEED_THRESHOLD = 0.16

# Tempo mínimo (segundos) para repetir a mesma letra mantida no ecrã
REPEAT_COOLDOWN_SECONDS = 1.5

# ==============================================================================
# PALETA DE CORES MODERNA (Formato BGR para OpenCV)
# ==============================================================================
COLOR_GLASS_DARK = (22, 20, 18)        # Vidro escuro translúcido
COLOR_GLASS_ELEVATED = (34, 30, 27)    # Cartões/botões elevados
COLOR_BORDER_SUBTLE = (78, 72, 66)     # Contorno hairline discreto
COLOR_TEXT_PRIMARY = (250, 248, 246)   # Branco quente nítido
COLOR_TEXT_SECONDARY = (182, 174, 166) # Cinzento suave
COLOR_TEXT_MUTED = (132, 125, 118)     # Placeholder / subtítulos

# Estados semafóricos modernos
COLOR_NEUTRAL_GRAY = (152, 144, 136)   # Slate neutro: sem mão ou transição
COLOR_WARN_AMBER = (42, 184, 255)      # Âmbar vibrante (BGR): a estabilizar
COLOR_VALID_EMERALD = (129, 214, 52)   # Verde Esmeralda moderno (BGR): validado
COLOR_ACCENT_CYAN = (235, 198, 90)     # Acento subtil para esqueleto neutro

# Botões flutuantes do dock
COLOR_BTN_BG = (42, 38, 34)
COLOR_BTN_HOVER = (66, 60, 54)
COLOR_BTN_ACTIVE = (118, 195, 52)
COLOR_BTN_DANGER = (72, 66, 178)
COLOR_BTN_DANGER_HOVER = (86, 78, 218)

# ==============================================================================
# MAPA DE CÉLULAS DA TABELA OFICIAL `assets/lgp_alphabet.jpg`
# (Permite destacar ao vivo a letra detetada diretamente sobre a imagem!)
# ==============================================================================
ALPHABET_GRID_COLS = (0.035, 0.218, 0.402, 0.584, 0.770, 0.964)
ALPHABET_GRID_ROWS = (0.033, 0.184, 0.342, 0.500, 0.656, 0.813, 0.962)
ALPHABET_LETTER_CELLS: dict[str, tuple[int, int]] = {
    "A": (0, 0), "B": (0, 1), "C": (0, 2), "D": (0, 3), "E": (0, 4),
    "F": (1, 0), "G": (1, 1), "H": (1, 2), "I": (1, 3), "J": (1, 4),
    "K": (2, 0), "L": (2, 1), "M": (2, 2), "N": (2, 3), "O": (2, 4),
    "P": (3, 0), "Q": (3, 1), "R": (3, 2), "S": (3, 3), "T": (3, 4),
    "U": (4, 0), "V": (4, 1), "W": (4, 2), "X": (4, 3), "Y": (4, 4),
    "Z": (5, 0),
}
