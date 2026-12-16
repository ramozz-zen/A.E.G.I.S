"""Classificador híbrido do Alfabeto Manual da Língua Gestual Portuguesa (LGP).

Calibrado diretamente para as 26 configurações de mão (A–Z) presentes na tabela
oficial `assets/lgp_alphabet.jpg` e para o comportamento real dos landmarks 3D
do MediaPipe (`hand_landmarks` + `hand_world_landmarks`):
- Correção isotrópica de proporção (`aspect_ratio`) para câmaras 16:9 e 4:3.
- Deteção robusta de dedo dobrado mesmo quando a flexão ocorre na articulação
  MCP (onde o MediaPipe reporta ângulos PIP de 95°–135°).
- Separação precisa de grupos próximos: A/B/Q, D/F/H/J, U/V/K/N/X, C/O/E/G/S/Z,
  I/L/T/R/Y e M/W/P.
- Invariante à mão esquerda ou direita.

Prioridade de inferência:
1. Modelo supervisionado Scikit-learn (`lgp_model.joblib`), se existir.
2. Modelo MediaPipe GestureRecognizer treinado para LGP (`lgp_gesture_recognizer.task`), se existir.
3. Classificador geométrico 3D contínuo LGP (A–Z).
"""

from dataclasses import dataclass
import math
from typing import Any

from feature_engineering import extract_landmark_features


@dataclass(frozen=True)
class _Pt3:
    """Ponto 3D isotrópico auxiliar."""

    x: float
    y: float
    z: float


def _clamp01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def _ramp_up(value: float, low: float, high: float) -> float:
    """Sobe linearmente de 0.0 em `low` até 1.0 em `high`."""
    if high <= low:
        return 1.0 if value >= high else 0.0
    return _clamp01((value - low) / (high - low))


def _ramp_down(value: float, low: float, high: float) -> float:
    """Desce linearmente de 1.0 em `low` até 0.0 em `high`."""
    return 1.0 - _ramp_up(value, low, high)


def _band(value: float, lo: float, hi: float, margin: float) -> float:
    """Devolve 1.0 dentro de `[lo, hi]` e decai suavemente numa margem externa."""
    if lo <= value <= hi:
        return 1.0
    if value < lo:
        return _ramp_up(value, lo - margin, lo)
    return _ramp_down(value, hi, hi + margin)


def _gmean(values: list[float]) -> float:
    """Média geométrica — penaliza fortemente qualquer condição falhada."""
    if not values:
        return 0.0
    prod = 1.0
    for v in values:
        if v <= 1e-4:
            return 0.0
        prod *= v
    return prod ** (1.0 / len(values))


def _to_isotropic(hand_landmarks, aspect_ratio: float = 16.0 / 9.0) -> list[_Pt3]:
    """Converte landmarks normalizados [0,1] para coordenadas isotrópicas 3D."""
    ar = max(aspect_ratio, 0.25)
    return [
        _Pt3(
            x=float(lm.x) * ar,
            y=float(lm.y),
            z=float(getattr(lm, "z", 0.0)) * ar,
        )
        for lm in hand_landmarks
    ]


def _to_world(world_landmarks) -> list[_Pt3]:
    """Converte `hand_world_landmarks` (metros) para pontos 3D."""
    return [
        _Pt3(
            x=float(lm.x),
            y=float(lm.y),
            z=float(getattr(lm, "z", 0.0)),
        )
        for lm in world_landmarks
    ]


def _dist2d(a: _Pt3, b: _Pt3) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _dist3d(a: _Pt3, b: _Pt3) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def _angle_deg_3d(a: _Pt3, b: _Pt3, c: _Pt3) -> float:
    """Ângulo 3D (graus) no vértice `b` entre os vetores `a-b` e `c-b`."""
    v1x, v1y, v1z = a.x - b.x, a.y - b.y, a.z - b.z
    v2x, v2y, v2z = c.x - b.x, c.y - b.y, c.z - b.z
    n1 = math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z)
    n2 = math.sqrt(v2x * v2x + v2y * v2y + v2z * v2z)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2)))
    return math.degrees(math.acos(cos_t))


def _vec_angle_deg_2d(v1: tuple[float, float], v2: tuple[float, float]) -> float:
    """Ângulo 2D (0..180 graus) entre dois vetores no plano da imagem."""
    n1 = math.hypot(v1[0], v1[1])
    n2 = math.hypot(v2[0], v2[1])
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_t = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos_t))


def _unit2d(dx: float, dy: float) -> tuple[float, float]:
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return 0.0, 0.0
    return dx / norm, dy / norm


@dataclass(frozen=True)
class _FingerMetrics:
    """Métricas contínuas de extensão, curvatura, flexão e direção de um dedo."""

    pip_angle: float       # Ângulo efetivo na articulação PIP (graus)
    dip_angle: float       # Ângulo na articulação DIP (graus)
    mcp_angle: float       # Ângulo na articulação MCP (graus)
    reach_ratio: float     # dist(tip, wrist) / dist(pip, wrist)
    tip_to_mcp: float      # dist(tip, mcp) / palm
    straight: float        # 0..1 (1 = claramente esticado)
    curled: float          # 0..1 (1 = dobrado/recolhido na palma — inclui flexão MCP real)
    curved: float          # 0..1 (1 = semi-curvado em arco aberto tipo C/O/Z)
    dir_x: float           # Componente X unitária 2D (MCP -> TIP)
    dir_y: float           # Componente Y unitária 2D (MCP -> TIP; negativo = CIMA)


def _measure_finger(
    iso: list[_Pt3],
    ang_pts: list[_Pt3],
    palm: float,
    mcp: int,
    pip: int,
    dip: int,
    tip: int,
    is_pinky: bool = False,
) -> _FingerMetrics:
    pip_ang = _angle_deg_3d(ang_pts[mcp], ang_pts[pip], ang_pts[dip])
    dip_ang = _angle_deg_3d(ang_pts[pip], ang_pts[dip], ang_pts[tip])
    mcp_ang = _angle_deg_3d(ang_pts[0], ang_pts[mcp], ang_pts[pip])
    overall_pip = _angle_deg_3d(ang_pts[mcp], ang_pts[pip], ang_pts[tip])
    eff_pip = 0.55 * pip_ang + 0.45 * overall_pip

    w_palm = max(_dist3d(ang_pts[0], ang_pts[9]), 1e-6)
    d_tip_w = _dist3d(ang_pts[tip], ang_pts[0])
    d_pip_w = max(_dist3d(ang_pts[pip], ang_pts[0]), 1e-6)
    reach = d_tip_w / d_pip_w
    tip_mcp = _dist3d(ang_pts[tip], ang_pts[mcp]) / w_palm

    # 1. Dedo esticado: PIP aberto + alcance longo + distância ponta-MCP alta
    min_tip_mcp = 0.52 if is_pinky else 0.68
    s_ang = _ramp_up(eff_pip, 132.0, 158.0)
    s_mcp = _ramp_up(mcp_ang, 108.0, 140.0)
    s_reach = _ramp_up(reach, 1.14, 1.36)
    s_len = _ramp_up(tip_mcp, min_tip_mcp - 0.14, min_tip_mcp + 0.14)
    straight = _gmean([s_ang, max(s_mcp, 0.35), s_reach, s_len])

    # 2. Dedo dobrado/recolhido na palma (calibrado para MediaPipe real):
    #    No MediaPipe real, dedos recolhidos em I, L, U, V, G têm muitas vezes
    #    eff_pip entre 95° e 132°, mas com `reach_ratio` baixo (< 1.16) e
    #    `mcp_angle` dobrado (< 120°), resultando em `straight == 0`.
    c_pip = _ramp_down(eff_pip, 88.0, 136.0)
    c_reach = _ramp_down(reach, 0.96, 1.24)
    c_mcp = _ramp_down(mcp_ang, 95.0, 135.0)
    c_len = _ramp_down(tip_mcp, 0.44 if is_pinky else 0.52, 0.70 if is_pinky else 0.82)
    curled = _clamp01(
        max(
            _gmean([c_pip, max(c_reach, c_len)]),
            _gmean([c_reach, c_mcp]),
        )
        * (1.0 - straight)
    )

    # 3. Dedo semi-curvado em arco aberto (C / O / Z):
    #    Exige que o dedo NÃO esteja reto (eff_pip < 152 e straight baixo)
    #    e que a ponta continue afastada do MCP (não esmagada na palma).
    curved = _gmean([
        _band(eff_pip, 96.0, 144.0, 16.0),
        _ramp_down(straight, 0.25, 0.72),
        _ramp_up(reach, 0.84, 1.05),
        _ramp_up(tip_mcp, 0.42 if is_pinky else 0.50, 0.66),
    ])

    ux, uy = _unit2d(iso[tip].x - iso[mcp].x, iso[tip].y - iso[mcp].y)
    return _FingerMetrics(
        pip_angle=eff_pip,
        dip_angle=dip_ang,
        mcp_angle=mcp_ang,
        reach_ratio=reach,
        tip_to_mcp=tip_mcp,
        straight=straight,
        curled=curled,
        curved=curved,
        dir_x=ux,
        dir_y=uy,
    )


def score_all_lgp_letters(
    hand_landmarks,
    aspect_ratio: float = 16.0 / 9.0,
    world_landmarks=None,
) -> dict[str, float]:
    """Calcula a pontuação contínua (0.0 a 1.0) para cada uma das 26 letras LGP.

    Todas as regras geométricas correspondem diretamente a `assets/lgp_alphabet.jpg`.
    """
    iso = _to_isotropic(hand_landmarks, aspect_ratio)
    ang = _to_world(world_landmarks) if world_landmarks is not None else iso

    palm = max(_dist2d(iso[0], iso[9]), 1e-6)
    w_palm = max(_dist3d(ang[0], ang[9]), 1e-6)
    w_palm_w = max(_dist3d(ang[5], ang[17]), 1e-6)

    idx = _measure_finger(iso, ang, palm, 5, 6, 7, 8)
    mid = _measure_finger(iso, ang, palm, 9, 10, 11, 12)
    rng = _measure_finger(iso, ang, palm, 13, 14, 15, 16)
    pnk = _measure_finger(iso, ang, palm, 17, 18, 19, 20, is_pinky=True)

    # ── Métricas do Polegar (1=CMC, 2=MCP, 3=IP, 4=TIP) ──────────────────────
    thumb_ip_ang = _angle_deg_3d(ang[2], ang[3], ang[4])
    thumb_overall_ang = _angle_deg_3d(ang[1], ang[2], ang[4])

    d_t_idx_mcp = _dist3d(ang[4], ang[5]) / w_palm
    d_t_idx_pip = _dist3d(ang[4], ang[6]) / w_palm
    d_t_mid_mcp = _dist3d(ang[4], ang[9]) / w_palm
    d_t_mid_pip = _dist3d(ang[4], ang[10]) / w_palm
    d_t_rng_pip = _dist3d(ang[4], ang[14]) / w_palm
    d_t_idx_tip = _dist3d(ang[4], ang[8]) / w_palm
    d_t_mid_tip = _dist3d(ang[4], ang[12]) / w_palm
    d_t_pnk_tip = _dist3d(ang[4], ang[20]) / w_palm

    d2_t_idx_tip = _dist2d(iso[4], iso[8]) / palm
    d2_t_mid_tip = _dist2d(iso[4], iso[12]) / palm
    thumb_idx_dist = min(d_t_idx_tip, d2_t_idx_tip * 1.05)

    # Polegar esticado e afastado da palma/dedos
    thumb_straight_ang = _ramp_up(min(thumb_ip_ang, thumb_overall_ang + 12.0), 120.0, 150.0)
    thumb_away_palm = _ramp_up(max(d_t_idx_mcp, d_t_mid_mcp * 0.88), 0.44, 0.72)
    thumb_not_across = _ramp_up(d_t_mid_pip, 0.42, 0.72)
    thumb_ext = _gmean([thumb_straight_ang, thumb_away_palm, thumb_not_across])
    thumb_tucked = _clamp01(1.0 - _ramp_up(thumb_ext, 0.25, 0.72))

    # Direção 2D do polegar (MCP 2 -> TIP 4) no ecrã
    t_dx = iso[4].x - iso[2].x
    t_dy = iso[4].y - iso[2].y
    t_ux, t_uy = _unit2d(t_dx, t_dy)
    t_len_2d = math.hypot(t_dx, t_dy) / palm

    # Direção absoluta do polegar: CIMA (B, T), BAIXO (Q), HORIZONTAL (A, L, Z)
    thumb_up = _gmean([
        _ramp_up(-t_uy, 0.50, 0.80),
        _ramp_up((iso[5].y - iso[4].y) / palm, 0.06, 0.36),
        _ramp_up(t_len_2d, 0.28, 0.52),
    ])
    thumb_down = _gmean([
        _ramp_up(t_uy, 0.52, 0.82),
        _ramp_up((iso[4].y - iso[5].y) / palm, 0.06, 0.38),
        _ramp_up(t_len_2d, 0.28, 0.52),
    ])
    thumb_horiz = _gmean([
        _ramp_up(abs(t_ux), 0.62, 0.88),
        _ramp_down(abs(t_uy), 0.36, 0.68),
        _ramp_up(t_len_2d, 0.28, 0.52),
    ])

    # ── Orientação da Palma e dos Dedos no plano da imagem ────────────────────
    palm_ux, palm_uy = _unit2d(iso[9].x - iso[0].x, iso[9].y - iso[0].y)

    # Vetor médio dos 4 dedos (D vs J vs F)
    f4_dx = sum(iso[t].x - iso[m].x for m, t in ((5, 8), (9, 12), (13, 16), (17, 20))) / 4.0
    f4_dy = sum(iso[t].y - iso[m].y for m, t in ((5, 8), (9, 12), (13, 16), (17, 20))) / 4.0
    f4_ux, f4_uy = _unit2d(f4_dx, f4_dy)
    f4_angle_from_up = _vec_angle_deg_2d((f4_ux, f4_uy), (0.0, -1.0))

    # Vetor médio indicador + médio (U, V, K, N, X)
    f2_dx = ((iso[8].x - iso[5].x) + (iso[12].x - iso[9].x)) * 0.5
    f2_dy = ((iso[8].y - iso[5].y) + (iso[12].y - iso[9].y)) * 0.5
    f2_ux, f2_uy = _unit2d(f2_dx, f2_dy)
    f2_angle_from_up = _vec_angle_deg_2d((f2_ux, f2_uy), (0.0, -1.0))
    f2_angle_from_down = _vec_angle_deg_2d((f2_ux, f2_uy), (0.0, 1.0))

    # Vetor médio 3 dedos indicador + médio + anelar (W vs M)
    f3_dx = ((iso[8].x - iso[5].x) + (iso[12].x - iso[9].x) + (iso[16].x - iso[13].x)) / 3.0
    f3_dy = ((iso[8].y - iso[5].y) + (iso[12].y - iso[9].y) + (iso[16].y - iso[13].y)) / 3.0
    f3_ux, f3_uy = _unit2d(f3_dx, f3_dy)

    # Vetor médio médio + anelar (P e H)
    mr_dx = ((iso[12].x - iso[9].x) + (iso[16].x - iso[13].x)) * 0.5
    mr_dy = ((iso[12].y - iso[9].y) + (iso[16].y - iso[13].y)) * 0.5
    mr_ux, mr_uy = _unit2d(mr_dx, mr_dy)

    # Afastamento entre indicador e médio (U vs V vs K vs X)
    idx_mid_gap = _dist3d(ang[8], ang[12]) / w_palm_w
    idx_mid_spread_deg = _vec_angle_deg_2d((idx.dir_x, idx.dir_y), (mid.dir_x, mid.dir_y))
    idx_mid_together = _clamp01(
        0.55 * _ramp_down(idx_mid_gap, 0.36, 0.62)
        + 0.45 * _ramp_down(idx_mid_spread_deg, 11.0, 22.0)
    )
    idx_mid_spread = _clamp01(
        0.55 * _ramp_up(idx_mid_gap, 0.42, 0.72)
        + 0.45 * _ramp_up(idx_mid_spread_deg, 13.0, 26.0)
    )

    # Ângulo entre indicador e polegar (L vs R vs T)
    idx_thumb_angle = _vec_angle_deg_2d((idx.dir_x, idx.dir_y), (t_ux, t_uy))

    # Helpers de grupos de dedos
    all4_straight = _gmean([idx.straight, mid.straight, rng.straight, pnk.straight])
    all4_curled = _gmean([idx.curled, mid.curled, rng.curled, pnk.curled])
    mrp_curled = _gmean([mid.curled, rng.curled, pnk.curled])
    mrp_straight = _gmean([mid.straight, rng.straight, pnk.straight])
    rp_curled = _gmean([rng.curled, pnk.curled])
    imr_straight = _gmean([idx.straight, mid.straight, rng.straight])
    im_straight = _gmean([idx.straight, mid.straight])
    imr_curled = _gmean([idx.curled, mid.curled, rng.curled])

    scores: dict[str, float] = {}

    # ==========================================================================
    # 1. A, B, Q — Punho fechado + Polegar esticado numa direção específica
    # ==========================================================================
    # B: Polegar para CIMA + 4 dedos fechados (Thumbs Up — imagem B)
    scores["B"] = _gmean([
        all4_curled,
        thumb_ext,
        thumb_up,
    ])

    # Q: Polegar para BAIXO + 4 dedos fechados (Thumbs Down — imagem Q)
    scores["Q"] = _gmean([
        all4_curled,
        thumb_ext,
        thumb_down,
    ])

    # A: Polegar HORIZONTAL + médio/anelar/mínimo fechados + indicador dobrado
    #    sobre/junto ao polegar (imagem A)
    idx_not_straight_a = _ramp_down(idx.straight, 0.20, 0.62)
    idx_over_thumb = max(
        idx.curled,
        _ramp_down(min(_dist3d(ang[8], ang[3]), _dist3d(ang[8], ang[4])) / w_palm, 0.30, 0.65),
    )
    scores["A"] = _gmean([
        mrp_curled,
        idx_not_straight_a,
        idx_over_thumb,
        thumb_ext,
        thumb_horiz,
    ])

    # ==========================================================================
    # 2. D, J, F, H — Mão aberta / 3-4 dedos esticados para cima ou inclinados
    # ==========================================================================
    # D: 4 dedos esticados juntos, mão inclinada diagonal/horizontal (palma para cima — imagem D)
    fingers_compact_4 = _ramp_down(
        (_dist3d(ang[8], ang[12]) + _dist3d(ang[12], ang[16]) + _dist3d(ang[16], ang[20])) / (3.0 * w_palm_w),
        0.38,
        0.72,
    )
    d_tilted = _band(f4_angle_from_up, 34.0, 92.0, 16.0)
    scores["D"] = _gmean([
        all4_straight,
        d_tilted,
        max(fingers_compact_4, 0.55),
    ])

    # J: 4 dedos esticados juntos na VERTICAL para cima + polegar aberto/afastado (imagem J)
    j_vertical = _ramp_down(f4_angle_from_up, 24.0, 44.0)
    thumb_open_for_j = _ramp_up(max(d_t_idx_mcp, d_t_idx_pip * 0.82), 0.45, 0.68)
    scores["J"] = _gmean([
        all4_straight,
        j_vertical,
        max(thumb_ext, thumb_open_for_j),
    ])

    # F: (Variante 1 da imagem F) 4 dedos verticais para cima com polegar encostado à palma,
    #    OU (Variante 2) indicador dobrado a tocar no polegar com médio+anelar+mínimo esticados para cima.
    f_v1 = _gmean([
        all4_straight,
        j_vertical,
        _ramp_down(max(d_t_idx_mcp, d_t_idx_pip * 0.85), 0.38, 0.56),
        thumb_tucked,
    ])
    mrp_up = _ramp_up(-mr_uy, 0.62, 0.90)
    f_v2 = _gmean([
        mrp_straight,
        mrp_up,
        _ramp_down(idx.straight, 0.25, 0.65),
        _ramp_down(thumb_idx_dist, 0.34, 0.58),
    ])
    scores["F"] = max(f_v1, f_v2)

    # H: Médio+anelar+mínimo esticados para cima, indicador dobrado/à frente SEM tocar
    #    no polegar, e polegar ABERTO (imagem H)
    mr_up_fingers = _gmean([mid.straight, rng.straight, max(pnk.straight, 0.65)])
    scores["H"] = _gmean([
        mr_up_fingers,
        mrp_up,
        _ramp_down(idx.straight, 0.20, 0.65),
        thumb_ext,
        _ramp_up(thumb_idx_dist, 0.48, 0.78),
    ])

    # ==========================================================================
    # 3. W, M — 3 dedos (indicador + médio + anelar) para CIMA (W) ou BAIXO (M)
    # ==========================================================================
    pnk_down_for_3 = max(pnk.curled, _ramp_down(pnk.straight, 0.30, 0.65))
    f3_up = _ramp_up(-f3_uy, 0.62, 0.90)
    f3_down = _ramp_up(f3_uy, 0.62, 0.90)

    scores["W"] = _gmean([
        imr_straight,
        pnk_down_for_3,
        f3_up,
    ])

    scores["M"] = _gmean([
        imr_straight,
        pnk_down_for_3,
        f3_down,
    ])

    # ==========================================================================
    # 4. P — Mão para BAIXO, indicador+polegar em círculo/pinça, médio+anelar para BAIXO
    # ==========================================================================
    mr_down = _ramp_up(mr_uy, 0.55, 0.88)
    p_fingers_down = _gmean([mid.straight, max(rng.straight, 0.55)])
    scores["P"] = _gmean([
        p_fingers_down,
        mr_down,
        _ramp_down(idx.straight, 0.25, 0.68),
        _ramp_down(thumb_idx_dist, 0.34, 0.62),
    ])

    # ==========================================================================
    # 5. U, V, K, N, X — 2 dedos (indicador + médio) esticados
    # ==========================================================================
    f2_up = _ramp_down(f2_angle_from_up, 22.0, 40.0)
    f2_down = _ramp_down(f2_angle_from_down, 28.0, 50.0)
    f2_horiz = _gmean([
        _ramp_up(abs(f2_ux), 0.70, 0.92),
        _band(f2_uy, -0.30, 0.58, 0.25),
    ])
    # K: indicador + médio ABERTOS em V e claramente inclinados na diagonal (imagem K)
    f2_diag_k = _band(f2_angle_from_up, 34.0, 82.0, 14.0)

    scores["N"] = _gmean([
        im_straight,
        rp_curled,
        f2_down,
    ])

    scores["X"] = _gmean([
        im_straight,
        rp_curled,
        f2_horiz,
        max(idx_mid_together, _ramp_down(idx_mid_spread_deg, 16.0, 30.0)),
    ])

    scores["U"] = _gmean([
        im_straight,
        rp_curled,
        f2_up,
        idx_mid_together,
    ])

    scores["V"] = _gmean([
        im_straight,
        rp_curled,
        f2_up,
        idx_mid_spread,
    ])

    scores["K"] = _gmean([
        im_straight,
        rp_curled,
        idx_mid_spread,
        f2_diag_k,
    ])

    # ==========================================================================
    # 6. I, L, T, R — Apenas indicador (ou apenas mínimo para I) ativo
    # ==========================================================================
    idx_up = _ramp_up(-idx.dir_y, 0.65, 0.92)
    idx_up_or_diag = _ramp_up(-idx.dir_y, 0.45, 0.80)
    idx_horiz = _gmean([
        _ramp_up(abs(idx.dir_x), 0.72, 0.94),
        _ramp_down(abs(idx.dir_y), 0.30, 0.62),
    ])

    # I: Apenas indicador reto para CIMA (polegar fechado — imagem I)
    #    OU apenas mínimo reto para CIMA (polegar fechado)
    i_by_index = _gmean([
        idx.straight,
        mrp_curled,
        idx_up,
        thumb_tucked,
    ])
    pnk_up = _ramp_up(-pnk.dir_y, 0.55, 0.88)
    i_by_pinky = _gmean([
        pnk.straight,
        imr_curled,
        pnk_up,
        thumb_tucked,
    ])
    scores["I"] = max(i_by_index, i_by_pinky)

    # T: Indicador HORIZONTAL + Polegar para CIMA (pistola — imagem T)
    scores["T"] = _gmean([
        idx.straight,
        mrp_curled,
        idx_horiz,
        thumb_ext,
        thumb_up,
    ])

    # L: Indicador para CIMA/diagonal + Polegar HORIZONTAL aberto em ângulo largo (imagem L)
    l_wide = _gmean([
        _ramp_up(idx_thumb_angle, 55.0, 82.0),
        _ramp_up(thumb_idx_dist, 0.92, 1.30),
    ])
    scores["L"] = _gmean([
        idx.straight,
        mrp_curled,
        idx_up_or_diag,
        thumb_ext,
        thumb_horiz,
        l_wide,
    ])

    # R: Bico/pinça aberta para cima-frente: só indicador (semi-reto a reto,
    #    ponta acima do PIP) + polegar em baixo com abertura moderada (imagem R)
    idx_beak_r = _gmean([
        _ramp_up(idx.pip_angle, 118.0, 152.0),
        _ramp_up((iso[6].y - iso[8].y) / palm, 0.08, 0.36),
    ])
    r_gap = _band(thumb_idx_dist, 0.44, 0.98, 0.22)
    r_angle = _band(idx_thumb_angle, 14.0, 62.0, 16.0)
    scores["R"] = _gmean([
        mrp_curled,
        idx_beak_r,
        thumb_ext,
        r_gap,
        r_angle,
    ])

    # ==========================================================================
    # 7. Y — Polegar + Mínimo esticados (Shaka — imagem Y)
    # ==========================================================================
    scores["Y"] = _gmean([
        pnk.straight,
        imr_curled,
        thumb_ext,
        _ramp_up(d_t_pnk_tip, 0.95, 1.45),
    ])

    # ==========================================================================
    # 8. C, Z, O — Formas curvas / arcos / círculo
    # ==========================================================================
    # C: Dedos curvados juntos em arco aberto + polegar em baixo (imagem C).
    #    Exige indicador e médio curvados (não retos) e anelar/mínimo fora do punho
    #    (distingue de Z, onde médio/anelar/mínimo estão fechados na palma).
    c_fingers_curved = _gmean([
        idx.curved,
        mid.curved,
        _ramp_down(rng.curled, 0.30, 0.72),
    ])
    c_not_straight_hand = _gmean([
        _ramp_down(idx.straight, 0.15, 0.55),
        _ramp_down(mid.straight, 0.25, 0.65),
    ])
    c_gap = _band(thumb_idx_dist, 0.54, 1.45, 0.20)
    c_vertical_opening = _ramp_up((iso[4].y - iso[8].y) / palm, 0.22, 0.55)
    c_not_fist = _ramp_up(mid.reach_ratio, 0.88, 1.04)
    scores["C"] = _gmean([
        c_fingers_curved,
        c_not_straight_hand,
        c_gap,
        c_vertical_opening,
        c_not_fist,
        _ramp_up(thumb_ip_ang, 115.0, 145.0),
    ])

    # Z: Mini-"C" só com INDICADOR curvado em gancho + POLEGAR horizontal em baixo,
    #    médio/anelar/mínimo FECHADOS na palma (imagem Z)
    z_idx_hook = _gmean([
        _band(idx.pip_angle, 78.0, 138.0, 20.0),
        _ramp_down(idx.straight, 0.25, 0.68),
        _ramp_up(idx.tip_to_mcp, 0.44, 0.68),
        _ramp_down((iso[6].y - iso[8].y) / palm, 0.08, 0.30),
    ])
    z_gap = _band(thumb_idx_dist, 0.42, 1.15, 0.20)
    scores["Z"] = _gmean([
        mrp_curled,
        z_idx_hook,
        thumb_ext,
        thumb_horiz,
        z_gap,
    ])

    # O: Dedos curvados em anel redondo OCO + ponta do polegar toca nas pontas (imagem O).
    #    `d_t_mid_pip` é alto (> 0.36) porque o centro do "O" é oco (distingue de E!).
    o_ring_open = _gmean([
        _band(idx.pip_angle, 98.0, 148.0, 16.0),
        _band(mid.pip_angle, 94.0, 148.0, 16.0),
        _ramp_up(idx.tip_to_mcp, 0.45, 0.62),
        _ramp_up(idx.reach_ratio, 0.82, 0.98),
        _ramp_up(d_t_mid_pip, 0.32, 0.50),
    ])
    o_touch = _gmean([
        _ramp_down(thumb_idx_dist, 0.24, 0.44),
        _ramp_down(min(d_t_mid_tip, d2_t_mid_tip), 0.36, 0.62),
    ])
    scores["O"] = _gmean([
        o_ring_open,
        o_touch,
        _ramp_down(all4_straight, 0.15, 0.55),
    ])

    # ==========================================================================
    # 9. E, G, S — Mão fechada / dobrada com polegar recolhido
    # ==========================================================================
    # E: Dedos dobrados/achatados na vertical com pontas pressionadas junto ao polegar
    #    SEM o espaço oco do "O" (`d_t_mid_pip` baixo OU PIP intermédio dobrado)
    e_no_straight = _gmean([
        _ramp_down(idx.straight, 0.10, 0.45),
        _ramp_down(mid.straight, 0.10, 0.45),
        _ramp_down(rng.straight, 0.15, 0.50),
    ])
    e_shape_flat = _gmean([
        _ramp_down(d_t_mid_pip, 0.22, 0.36),
        _band(idx.pip_angle, 58.0, 142.0, 14.0),
    ])
    e_shape_claw = _gmean([
        _band(idx.pip_angle, 56.0, 94.0, 12.0),
        _band(mid.pip_angle, 52.0, 94.0, 12.0),
        _ramp_down(d_t_mid_pip, 0.24, 0.38),
    ])
    e_tips_near_thumb = _gmean([
        _ramp_down(thumb_idx_dist, 0.26, 0.45),
        _ramp_down(min(d_t_mid_tip, d2_t_mid_tip), 0.34, 0.56),
    ])
    e_upright = _ramp_up(-palm_uy, 0.45, 0.85)
    scores["E"] = _gmean([
        e_no_straight,
        max(e_shape_flat, e_shape_claw),
        e_tips_near_thumb,
        e_upright,
        thumb_tucked,
    ])

    # Punho cerrado base para G e S (todos os dedos fechados em punho)
    avg_pip = (idx.pip_angle + mid.pip_angle + rng.pip_angle + pnk.pip_angle) * 0.25
    tight_fist = _gmean([
        all4_curled,
        _ramp_down(avg_pip, 88.0, 114.0),
        thumb_tucked,
    ])

    # S: Punho cerrado vertical com polegar cruzado/apoiado à frente dos dedos médios (imagem S)
    thumb_across_front = _gmean([
        _ramp_down(d_t_mid_pip, 0.34, 0.56),
        _ramp_down(d_t_rng_pip, 0.46, 0.78),
        _ramp_up(-palm_uy, 0.42, 0.82),
    ])
    scores["S"] = _gmean([
        tight_fist,
        thumb_across_front,
        _ramp_up(thumb_idx_dist, 0.26, 0.52),
    ])

    # G: Punho cerrado compacto com polegar recolhido junto ao indicador (imagem G)
    thumb_beside_index = _gmean([
        _ramp_down(d_t_idx_pip, 0.36, 0.64),
        _ramp_up(d_t_rng_pip - d_t_idx_pip, 0.02, 0.22),
        _ramp_up(d_t_mid_pip, 0.16, 0.34),
    ])
    scores["G"] = _gmean([
        tight_fist,
        thumb_beside_index,
        _ramp_down(idx.pip_angle, 52.0, 108.0),
    ])

    return scores


def classify_lgp_geometric(
    hand_landmarks,
    aspect_ratio: float = 16.0 / 9.0,
    world_landmarks=None,
) -> tuple[str, float]:
    """Classifica letras estáticas A–Z da LGP correspondentes a `assets/lgp_alphabet.jpg`.

    Devolve `(letra, confianca)` onde `confianca` varia entre `0.0` e `0.98`.
    Quando o gesto é ambíguo (margem curta entre 1.ª e 2.ª letra ou pontuação
    fraca), devolve confiança baixa ou `("", 0.0)` para ativar o Modo Silencioso.
    """
    scores = score_all_lgp_letters(
        hand_landmarks,
        aspect_ratio=aspect_ratio,
        world_landmarks=world_landmarks,
    )
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not ranked:
        return "", 0.0

    best_letter, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0

    if best_score < 0.42:
        return "", 0.0

    margin = best_score - second_score
    margin_factor = _ramp_up(margin, 0.04, 0.22)

    confidence = best_score * (0.76 + 0.22 * margin_factor)
    confidence = min(0.98, max(0.0, confidence))
    return best_letter, confidence


def predict_lgp_sign(
    result: Any,
    hand_index: int,
    sklearn_model: Any = None,
    use_task_gestures: bool = False,
    aspect_ratio: float = 16.0 / 9.0,
    smoothed_landmarks: Any = None,
) -> tuple[str, float]:
    """Executa inferência unificada e devolve `(letra, confianca)`."""
    hand_landmarks = (
        smoothed_landmarks
        if smoothed_landmarks is not None
        else result.hand_landmarks[hand_index]
    )
    world_landmarks = None
    if getattr(result, "hand_world_landmarks", None):
        if hand_index < len(result.hand_world_landmarks):
            world_landmarks = result.hand_world_landmarks[hand_index]

    # Prioridade 1: Modelo Scikit-learn treinado (RandomForest / MLP / SVM)
    if sklearn_model is not None:
        expected_features = getattr(sklearn_model, "n_features_in_", 63)
        include_orient = expected_features >= 75
        feats = extract_landmark_features(
            hand_landmarks, include_orientation_descriptors=include_orient
        ).reshape(1, -1)

        label = str(sklearn_model.predict(feats)[0])
        if hasattr(sklearn_model, "predict_proba"):
            confidence = float(sklearn_model.predict_proba(feats).max())
        else:
            confidence = 0.85
        return label, confidence

    # Prioridade 2: Modelo MediaPipe GestureRecognizer treinado para LGP
    if use_task_gestures and getattr(result, "gestures", None):
        categories = result.gestures[hand_index]
        if categories:
            top = categories[0]
            return str(top.category_name), float(top.score)
        return "", 0.0

    # Prioridade 3: Classificador geométrico 3D contínuo LGP (A–Z)
    return classify_lgp_geometric(
        hand_landmarks,
        aspect_ratio=aspect_ratio,
        world_landmarks=world_landmarks,
    )
