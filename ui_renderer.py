"""Interface gráfica moderna (Camera-First HUD) para o Tradutor LGP.

Características principais:
- Câmara em ecrã inteiro 16:9 HD (95%+ de área útil de vídeo, sem barra lateral pesada).
- Corte inteligente proporcional (cover-crop) sem distorcer a imagem nem desalinhar
  o esqueleto da mão.
- Cartões e dock flutuantes translúcidos (glassmorphism) com cantos arredondados
  anti-aliased e tipografia nítida com acentuação portuguesa (via Pillow/Segoe UI,
  com fallback automático para OpenCV).
- Anel radial de estabilidade no canto superior direito + pré-visualização imediata
  da letra em formação.
- Painel flutuante da tabela oficial LGP (`assets/lgp_alphabet.jpg`) com destaque
  em tempo real sobre a célula da letra detetada.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont

    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False

from config import (
    ALPHABET_GRID_COLS,
    ALPHABET_GRID_ROWS,
    ALPHABET_LETTER_CELLS,
    COLOR_ACCENT_CYAN,
    COLOR_BORDER_SUBTLE,
    COLOR_BTN_ACTIVE,
    COLOR_BTN_BG,
    COLOR_BTN_DANGER,
    COLOR_BTN_DANGER_HOVER,
    COLOR_BTN_HOVER,
    COLOR_GLASS_DARK,
    COLOR_GLASS_ELEVATED,
    COLOR_NEUTRAL_GRAY,
    COLOR_TEXT_MUTED,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    COLOR_VALID_EMERALD,
    COLOR_WARN_AMBER,
    FRAME_HEIGHT,
    FRAME_WIDTH,
)
from stabilizer import RecognitionStatus, StabilizerOutput


@dataclass
class UIButton:
    """Botão clicável flutuante no dock inferior."""

    action: str
    label: str
    shortcut: str
    rect: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    is_danger: bool = False


def get_status_color(status: RecognitionStatus) -> tuple[int, int, int]:
    """Devolve a cor BGR associada ao estado atual da máquina de estados."""
    if status == RecognitionStatus.VALIDATED:
        return COLOR_VALID_EMERALD
    if status == RecognitionStatus.STABILIZING:
        return COLOR_WARN_AMBER
    return COLOR_NEUTRAL_GRAY


def get_skeleton_color(status: RecognitionStatus) -> tuple[int, int, int]:
    """Cor elegante para o esqueleto da mão sobre o vídeo."""
    if status == RecognitionStatus.VALIDATED:
        return COLOR_VALID_EMERALD
    if status == RecognitionStatus.STABILIZING:
        return COLOR_WARN_AMBER
    return COLOR_ACCENT_CYAN


def _bgr_to_rgba(bgr: tuple[int, int, int], alpha: int = 255) -> tuple[int, int, int, int]:
    return (bgr[2], bgr[1], bgr[0], alpha)


def _make_rounded_mask(w: int, h: int, radius: int) -> np.ndarray:
    """Cria máscara binária suave (uint8 0..255) de retângulo com cantos arredondados."""
    r = max(1, min(radius, w // 2, h // 2))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (r, 0), (w - r - 1, h - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (w - 1, h - r - 1), 255, -1)
    cv2.circle(mask, (r, r), r, 255, -1, cv2.LINE_AA)
    cv2.circle(mask, (w - r - 1, r), r, 255, -1, cv2.LINE_AA)
    cv2.circle(mask, (r, h - r - 1), r, 255, -1, cv2.LINE_AA)
    cv2.circle(mask, (w - r - 1, h - r - 1), r, 255, -1, cv2.LINE_AA)
    return mask


def _draw_rounded_border(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    radius: int,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    """Desenha contorno anti-aliased com cantos arredondados."""
    r = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    # Retas
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
    # Arcos nos cantos
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


def _draw_glass_panel(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    radius: int = 16,
    bg_color: tuple[int, int, int] = COLOR_GLASS_DARK,
    alpha: float = 0.72,
    border_color: tuple[int, int, int] | None = COLOR_BORDER_SUBTLE,
    border_thickness: int = 1,
    blur: bool = True,
) -> None:
    """Renderiza painel flutuante translúcido com efeito vidro fosco (rápido em ROI)."""
    h_img, w_img = canvas.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w_img, x2), min(h_img, y2)
    rw, rh = x2c - x1c, y2c - y1c
    if rw <= 2 or rh <= 2:
        return

    roi = canvas[y1c:y2c, x1c:x2c]
    if blur:
        # Blur rápido via redução 4x -> efeito frosted glass sem custo de FPS
        small_w, small_h = max(4, rw // 4), max(4, rh // 4)
        blurred = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(blurred, (5, 5), 0)
        blurred = cv2.resize(blurred, (rw, rh), interpolation=cv2.INTER_LINEAR)
    else:
        blurred = roi

    tint = np.empty_like(roi)
    tint[:] = bg_color
    blended = cv2.addWeighted(tint, alpha, blurred, 1.0 - alpha, 0)

    mask = _make_rounded_mask(rw, rh, radius)
    mask_f = (mask.astype(np.float32) / 255.0)[:, :, None]
    composed = (blended.astype(np.float32) * mask_f + roi.astype(np.float32) * (1.0 - mask_f)).astype(np.uint8)
    canvas[y1c:y2c, x1c:x2c] = composed

    if border_color is not None and border_thickness > 0:
        _draw_rounded_border(canvas, x1c, y1c, x2c - 1, y2c - 1, radius, border_color, border_thickness)


class _TextEngine:
    """Motor de tipografia nítida (Segoe UI / Arial via Pillow, fallback OpenCV)."""

    def __init__(self) -> None:
        self._fonts: dict[tuple[int, bool], object] = {}
        self._regular_path = self._find_font(bold=False)
        self._bold_path = self._find_font(bold=True)

    @staticmethod
    def _find_font(bold: bool) -> str | None:
        if not _HAS_PIL:
            return None
        win_fonts = Path(os.environ["WINDIR"]) / "Fonts" if os.environ.get("WINDIR") else None
        font_names = (
            ["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"]
            if bold
            else ["segoeui.ttf", "arial.ttf"]
        )
        candidates: list[Path] = []
        if win_fonts is not None:
            candidates.extend(win_fonts / name for name in font_names)
        candidates.append(
            Path(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
                if bold
                else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
            )
        )
        for path in candidates:
            if path.is_file():
                return str(path)
        return None

    def _get_font(self, size: int, bold: bool = False):
        key = (size, bold)
        if key not in self._fonts:
            path = self._bold_path if bold else self._regular_path
            if path:
                self._fonts[key] = ImageFont.truetype(path, size)
            else:
                self._fonts[key] = ImageFont.load_default()
        return self._fonts[key]

    def measure(self, text: str, size: int, bold: bool = False) -> tuple[int, int]:
        if _HAS_PIL:
            font = self._get_font(size, bold)
            bbox = font.getbbox(text)
            return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])
        scale = size / 28.0
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2 if bold else 1)
        return w, h

    def draw(
        self,
        canvas: np.ndarray,
        text: str,
        x: int,
        y: int,
        size: int,
        color_bgr: tuple[int, int, int],
        bold: bool = False,
        anchor: str = "lt",  # "lt" = left-top, "mm" = center, "lm" = left-middle
    ) -> None:
        if not text:
            return
        if not _HAS_PIL:
            # Fallback OpenCV sem acentos
            ascii_text = (
                text.replace("ã", "a").replace("á", "a").replace("à", "a")
                .replace("é", "e").replace("ê", "e").replace("í", "i")
                .replace("ó", "o").replace("õ", "o").replace("ú", "u")
                .replace("ç", "c").replace("«", '"').replace("»", '"')
                .replace("—", "-")
            )
            scale = size / 28.0
            thick = 2 if bold else 1
            (tw, th), _ = cv2.getTextSize(ascii_text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            ox = x - tw // 2 if anchor.startswith("m") else x
            oy = y + th // 2 if anchor.endswith("m") else y + th
            cv2.putText(canvas, ascii_text, (ox, oy), cv2.FONT_HERSHEY_SIMPLEX, scale, color_bgr, thick, cv2.LINE_AA)
            return

        font = self._get_font(size, bold)
        bbox = font.getbbox(text)
        tw = max(1, int(bbox[2] - bbox[0]))
        th = max(1, int(bbox[3] - bbox[1]))
        pad = 6

        if anchor == "mm":
            left = int(x - tw / 2) - pad
            top = int(y - th / 2) - pad
        elif anchor == "lm":
            left = int(x) - pad
            top = int(y - th / 2) - pad
        else:  # "lt"
            left = int(x) - pad
            top = int(y) - pad

        h_img, w_img = canvas.shape[:2]
        x1 = max(0, left)
        y1 = max(0, top)
        x2 = min(w_img, left + tw + pad * 2)
        y2 = min(h_img, top + th + pad * 2)
        if x2 <= x1 or y2 <= y1:
            return

        roi_rgb = cv2.cvtColor(canvas[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(roi_rgb)
        draw = ImageDraw.Draw(pil_img)
        draw_x = (left - x1) + pad - bbox[0]
        draw_y = (top - y1) + pad - bbox[1]
        draw.text((draw_x, draw_y), text, font=font, fill=(color_bgr[2], color_bgr[1], color_bgr[0]))
        canvas[y1:y2, x1:x2] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


class LGPInterfaceRenderer:
    """Gere o layout Camera-First (vídeo 16:9 completo + HUD flutuante translúcido)."""

    def __init__(self, alphabet_image_path: Path, model_name: str) -> None:
        self.model_name = model_name
        self.show_practice_help = False
        self.hover_pos: tuple[int, int] = (-1, -1)
        self.buttons: list[UIButton] = []
        self._text = _TextEngine()
        self._alphabet_img = self._load_alphabet_image(alphabet_image_path)
        self._dock_rect = (0, 0, 0, 0)
        self._text_box_end_x = 0
        self._build_layout()

    @staticmethod
    def _load_alphabet_image(path: Path) -> np.ndarray | None:
        """Carrega e redimensiona a tabela oficial do Alfabeto Manual LGP."""
        if not path.is_file():
            return None
        img = cv2.imread(str(path))
        if img is None:
            return None
        target_w = 408
        ratio = target_w / img.shape[1]
        target_h = int(img.shape[0] * ratio)
        return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)

    def _build_layout(self) -> None:
        """Define a geometria compacta do dock inferior flutuante."""
        dock_w = min(1060, FRAME_WIDTH - 40)
        dock_h = 62
        dock_x1 = (FRAME_WIDTH - dock_w) // 2
        dock_y1 = FRAME_HEIGHT - dock_h - 18
        dock_x2 = dock_x1 + dock_w
        dock_y2 = dock_y1 + dock_h
        self._dock_rect = (dock_x1, dock_y1, dock_x2, dock_y2)

        # Botões compactos alinhados à direita dentro do dock
        btn_specs = [
            ("space", "Espaço", "Space", 84, False),
            ("backspace", "Apagar", "Bksp", 82, False),
            ("clear", "Limpar", "C", 78, False),
            ("help", "Alfabeto", "H", 92, False),
            ("exit", "Sair", "Esc", 64, True),
        ]
        gap = 8
        pad_r = 12
        btn_h = 40
        btn_y1 = dock_y1 + (dock_h - btn_h) // 2
        btn_y2 = btn_y1 + btn_h

        total_btns_w = sum(spec[3] for spec in btn_specs) + gap * (len(btn_specs) - 1)
        cursor_x = dock_x2 - pad_r - total_btns_w
        self._text_box_end_x = cursor_x - 16

        self.buttons = []
        for action, label, shortcut, bw, is_danger in btn_specs:
            self.buttons.append(
                UIButton(
                    action=action,
                    label=label,
                    shortcut=shortcut,
                    rect=(cursor_x, btn_y1, cursor_x + bw, btn_y2),
                    is_danger=is_danger,
                )
            )
            cursor_x += bw + gap

    def handle_mouse_move(self, x: int, y: int) -> None:
        """Atualiza posição do rato para efeito hover nos botões."""
        self.hover_pos = (x, y)

    def hit_test_button(self, x: int, y: int) -> str | None:
        """Devolve o nome da ação se o clique atingir um botão, caso contrário None."""
        for btn in self.buttons:
            x1, y1, x2, y2 = btn.rect
            if x1 <= x <= x2 and y1 <= y <= y2:
                return btn.action
        return None

    @staticmethod
    def _fit_frame_cover(frame: np.ndarray) -> tuple[np.ndarray, float, float, float, float]:
        """Adapta o frame da câmara a 1280x720 sem distorção (cover crop).

        Devolve `(frame_1280x720, scale_x, scale_y, offset_x, offset_y)` para mapear
        landmarks normalizados exatamente para os píxeis finais.
        """
        fh, fw = frame.shape[:2]
        scale = max(FRAME_WIDTH / fw, FRAME_HEIGHT / fh)
        scaled_w = int(round(fw * scale))
        scaled_h = int(round(fh * scale))

        if scaled_w != fw or scaled_h != fh:
            interp = cv2.INTER_LINEAR if scale > 1.0 else cv2.INTER_AREA
            resized = cv2.resize(frame, (scaled_w, scaled_h), interpolation=interp)
        else:
            resized = frame.copy()

        off_x = (scaled_w - FRAME_WIDTH) // 2
        off_y = (scaled_h - FRAME_HEIGHT) // 2
        cropped = resized[off_y : off_y + FRAME_HEIGHT, off_x : off_x + FRAME_WIDTH].copy()
        return cropped, float(scaled_w), float(scaled_h), float(off_x), float(off_y)

    def draw_hand_skeleton(
        self,
        canvas: np.ndarray,
        hand_landmarks,
        status: RecognitionStatus,
        scale_w: float,
        scale_h: float,
        off_x: float,
        off_y: float,
    ) -> None:
        """Desenha esqueleto minimalista com brilho suave sobre a mão."""
        skel_color = get_skeleton_color(status)
        points = [
            (int(round(lm.x * scale_w - off_x)), int(round(lm.y * scale_h - off_y)))
            for lm in hand_landmarks
        ]

        # Camada translúcida para brilho subtil das linhas
        overlay = canvas.copy()
        for conn in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(overlay, points[conn.start], points[conn.end], skel_color, 5, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, canvas)

        # Linhas principais finas e nítidas
        for conn in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(canvas, points[conn.start], points[conn.end], skel_color, 2, cv2.LINE_AA)

        # Pontos articulares discretos (pontas dos dedos ligeiramente destacadas)
        fingertips = {4, 8, 12, 16, 20}
        for idx, pt in enumerate(points):
            if idx in fingertips:
                cv2.circle(canvas, pt, 6, skel_color, -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
            elif idx == 0:
                cv2.circle(canvas, pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, 5, skel_color, 2, cv2.LINE_AA)
            else:
                cv2.circle(canvas, pt, 3, (245, 245, 245), -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, 3, skel_color, 1, cv2.LINE_AA)

    def _draw_top_status_pill(self, canvas: np.ndarray, stab: StabilizerOutput) -> None:
        """Desenha pílula compacta no canto superior esquerdo."""
        state_color = get_status_color(stab.status)
        msg = stab.status_message
        tw, _ = self._text.measure(msg, size=14, bold=True)
        pill_w = max(210, min(370, tw + 56))
        pill_h = 40
        x1, y1 = 20, 18
        x2, y2 = x1 + pill_w, y1 + pill_h

        border = state_color if stab.status != RecognitionStatus.IDLE else COLOR_BORDER_SUBTLE
        _draw_glass_panel(canvas, x1, y1, x2, y2, radius=20, alpha=0.72, border_color=border)

        # Ponto luminoso de estado
        dot_x, dot_y = x1 + 21, y1 + pill_h // 2
        if stab.status != RecognitionStatus.IDLE:
            glow = canvas[dot_y - 11 : dot_y + 11, dot_x - 11 : dot_x + 11].copy()
            cv2.circle(glow, (11, 11), 9, state_color, -1, cv2.LINE_AA)
            canvas[dot_y - 11 : dot_y + 11, dot_x - 11 : dot_x + 11] = cv2.addWeighted(
                glow, 0.35, canvas[dot_y - 11 : dot_y + 11, dot_x - 11 : dot_x + 11], 0.65, 0
            )
        cv2.circle(canvas, (dot_x, dot_y), 5, state_color, -1, cv2.LINE_AA)

        self._text.draw(
            canvas,
            msg,
            x1 + 38,
            y1 + pill_h // 2,
            size=14,
            color_bgr=COLOR_TEXT_PRIMARY,
            bold=True,
            anchor="lm",
        )

    def _draw_letter_badge(self, canvas: np.ndarray, stab: StabilizerOutput) -> None:
        """Desenha cartão compacto no canto superior direito com anel radial."""
        card_w, card_h = 134, 142
        x1 = FRAME_WIDTH - card_w - 20
        y1 = 18
        x2 = x1 + card_w
        y2 = y1 + card_h

        state_color = get_status_color(stab.status)
        border = state_color if stab.status != RecognitionStatus.IDLE else COLOR_BORDER_SUBTLE
        _draw_glass_panel(canvas, x1, y1, x2, y2, radius=22, alpha=0.74, border_color=border)

        cx = x1 + card_w // 2
        cy = y1 + 58
        ring_r = 40

        # Trilha do anel radial
        cv2.circle(canvas, (cx, cy), ring_r, (58, 54, 50), 5, cv2.LINE_AA)

        # Progresso do anel radial (estabilidade)
        if stab.status == RecognitionStatus.VALIDATED:
            ratio = 1.0
        elif stab.status == RecognitionStatus.STABILIZING:
            ratio = max(0.08, stab.stability_frames / max(1, stab.required_frames))
        else:
            ratio = 0.0

        if ratio > 0.0:
            end_angle = int(round(360 * min(1.0, ratio)))
            cv2.ellipse(
                canvas,
                (cx, cy),
                (ring_r, ring_r),
                -90,
                0,
                end_angle,
                state_color,
                5,
                cv2.LINE_AA,
            )

        # Letra em destaque no centro do anel
        if stab.status == RecognitionStatus.VALIDATED:
            letter = stab.display_letter
            letter_color = COLOR_TEXT_PRIMARY
        elif stab.status == RecognitionStatus.STABILIZING and stab.candidate_letter:
            letter = stab.candidate_letter
            letter_color = COLOR_WARN_AMBER
        else:
            letter = "—"
            letter_color = COLOR_TEXT_MUTED

        self._text.draw(
            canvas,
            letter,
            cx,
            cy - 2,
            size=44 if letter != "—" else 30,
            color_bgr=letter_color,
            bold=True,
            anchor="mm",
        )

        # Rodapé compacto do cartão: confiança ou etiqueta LGP
        if stab.confidence > 0.05:
            footer = f"{int(round(stab.confidence * 100))}% precisão"
            footer_col = state_color
        else:
            footer = "LGP • A–Z"
            footer_col = COLOR_TEXT_SECONDARY

        self._text.draw(
            canvas,
            footer,
            cx,
            y2 - 20,
            size=12,
            color_bgr=footer_col,
            bold=True,
            anchor="mm",
        )

    def _draw_alphabet_panel(self, canvas: np.ndarray, stab: StabilizerOutput) -> None:
        """Painel flutuante da tabela oficial LGP com destaque ao vivo da letra."""
        if not self.show_practice_help or self._alphabet_img is None:
            return

        ih, iw = self._alphabet_img.shape[:2]
        header_h = 34
        pad = 10
        panel_w = iw + pad * 2
        panel_h = ih + header_h + pad * 2

        px1 = FRAME_WIDTH - panel_w - 20
        py1 = 172
        # Garante que não sobrepõe o dock inferior
        max_py2 = self._dock_rect[1] - 12
        if py1 + panel_h > max_py2:
            avail_h = max(180, max_py2 - py1 - header_h - pad * 2)
            scale = avail_h / ih
            iw = int(round(iw * scale))
            ih = int(round(ih * scale))
            img_show = cv2.resize(self._alphabet_img, (iw, ih), interpolation=cv2.INTER_AREA)
            panel_w = iw + pad * 2
            panel_h = ih + header_h + pad * 2
            px1 = FRAME_WIDTH - panel_w - 20
        else:
            img_show = self._alphabet_img.copy()

        px2 = px1 + panel_w
        py2 = py1 + panel_h

        _draw_glass_panel(
            canvas,
            px1,
            py1,
            px2,
            py2,
            radius=18,
            alpha=0.84,
            border_color=COLOR_BORDER_SUBTLE,
        )

        self._text.draw(
            canvas,
            "Alfabeto Manual LGP",
            px1 + 14,
            py1 + 20,
            size=14,
            color_bgr=COLOR_TEXT_PRIMARY,
            bold=True,
            anchor="lm",
        )
        self._text.draw(
            canvas,
            "[H] fechar",
            px2 - 74,
            py1 + 20,
            size=12,
            color_bgr=COLOR_TEXT_MUTED,
            bold=False,
            anchor="lm",
        )

        # Destaca diretamente na tabela a célula da letra detetada/em formação
        active_letter = (
            stab.display_letter
            if stab.status == RecognitionStatus.VALIDATED
            else stab.candidate_letter
        )
        if active_letter in ALPHABET_LETTER_CELLS:
            row, col = ALPHABET_LETTER_CELLS[active_letter]
            cx1 = int(round(ALPHABET_GRID_COLS[col] * iw))
            cx2 = int(round(ALPHABET_GRID_COLS[col + 1] * iw))
            cy1 = int(round(ALPHABET_GRID_ROWS[row] * ih))
            cy2 = int(round(ALPHABET_GRID_ROWS[row + 1] * ih))
            hi_col = get_status_color(stab.status)
            tint = img_show[cy1:cy2, cx1:cx2].copy()
            color_patch = np.full_like(tint, hi_col)
            img_show[cy1:cy2, cx1:cx2] = cv2.addWeighted(color_patch, 0.22, tint, 0.78, 0)
            cv2.rectangle(img_show, (cx1, cy1), (cx2, cy2), hi_col, 3, cv2.LINE_AA)

        ix1 = px1 + pad
        iy1 = py1 + header_h + 2
        canvas[iy1 : iy1 + ih, ix1 : ix1 + iw] = img_show
        cv2.rectangle(canvas, (ix1, iy1), (ix1 + iw, iy1 + ih), COLOR_BORDER_SUBTLE, 1)

    def _draw_bottom_dock(self, canvas: np.ndarray, spelled_text: str) -> None:
        """Desenha dock inferior flutuante com texto traduzido + botões compactos."""
        dx1, dy1, dx2, dy2 = self._dock_rect
        _draw_glass_panel(
            canvas,
            dx1,
            dy1,
            dx2,
            dy2,
            radius=20,
            alpha=0.76,
            border_color=COLOR_BORDER_SUBTLE,
        )

        # Área de texto traduzido (lado esquerdo do dock)
        text_x = dx1 + 22
        text_cy = (dy1 + dy2) // 2
        max_text_w = max(120, self._text_box_end_x - text_x - 10)

        blink_on = int(time.monotonic() * 2.0) % 2 == 0
        if spelled_text:
            shown = spelled_text
            # Mostra os últimos caracteres se ultrapassar a largura disponível
            while len(shown) > 1 and self._text.measure(shown + "|", size=22, bold=True)[0] > max_text_w:
                shown = shown[1:]
            display_str = shown + ("|" if blink_on else " ")
            self._text.draw(
                canvas,
                display_str,
                text_x,
                text_cy,
                size=22,
                color_bgr=COLOR_TEXT_PRIMARY,
                bold=True,
                anchor="lm",
            )
        else:
            placeholder = "Faça um gesto LGP para escrever..."
            self._text.draw(
                canvas,
                placeholder,
                text_x,
                text_cy,
                size=16,
                color_bgr=COLOR_TEXT_MUTED,
                bold=False,
                anchor="lm",
            )

        # Separador vertical subtil entre texto e botões
        div_x = self._text_box_end_x + 4
        cv2.line(canvas, (div_x, dy1 + 14), (div_x, dy2 - 14), COLOR_BORDER_SUBTLE, 1, cv2.LINE_AA)

        # Botões arredondados modernos
        hx, hy = self.hover_pos
        for btn in self.buttons:
            bx1, by1, bx2, by2 = btn.rect
            is_hovered = bx1 <= hx <= bx2 and by1 <= hy <= by2
            is_active = btn.action == "help" and self.show_practice_help

            if is_active:
                bg = COLOR_BTN_ACTIVE
                border = COLOR_VALID_EMERALD
                txt_col = (18, 22, 18)
            elif btn.is_danger:
                bg = COLOR_BTN_DANGER_HOVER if is_hovered else COLOR_BTN_DANGER
                border = (110, 102, 230) if is_hovered else (90, 84, 180)
                txt_col = COLOR_TEXT_PRIMARY
            elif is_hovered:
                bg = COLOR_BTN_HOVER
                border = (115, 110, 104)
                txt_col = COLOR_TEXT_PRIMARY
            else:
                bg = COLOR_BTN_BG
                border = COLOR_BORDER_SUBTLE
                txt_col = COLOR_TEXT_PRIMARY

            _draw_glass_panel(
                canvas,
                bx1,
                by1,
                bx2,
                by2,
                radius=12,
                bg_color=bg,
                alpha=0.88 if (is_hovered or is_active) else 0.72,
                border_color=border,
                blur=False,
            )

            self._text.draw(
                canvas,
                btn.label,
                (bx1 + bx2) // 2,
                (by1 + by2) // 2,
                size=13,
                color_bgr=txt_col,
                bold=True,
                anchor="mm",
            )

    def render(
        self,
        frame: np.ndarray,
        hand_landmarks,
        stab: StabilizerOutput,
        spelled_text: str,
    ) -> np.ndarray:
        """Compõe o frame final: 100% câmara HD + HUD translúcido minimalista."""
        canvas, scale_w, scale_h, off_x, off_y = self._fit_frame_cover(frame)

        if hand_landmarks is not None:
            self.draw_hand_skeleton(
                canvas,
                hand_landmarks,
                stab.status,
                scale_w=scale_w,
                scale_h=scale_h,
                off_x=off_x,
                off_y=off_y,
            )

        self._draw_top_status_pill(canvas, stab)
        self._draw_letter_badge(canvas, stab)
        self._draw_alphabet_panel(canvas, stab)
        self._draw_bottom_dock(canvas, spelled_text)
        return canvas
