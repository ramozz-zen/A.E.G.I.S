"""Ponto de entrada principal da aplicação PAP — Tradutor de Alfabeto LGP.

Integra captura de webcam em HD 16:9, MediaPipe GestureRecognizer, suavização
adaptativa de landmarks, classificador geométrico LGP calibrado para a tabela
oficial (`assets/lgp_alphabet.jpg`), filtro temporal de estabilidade e interface
flutuante moderna focada na câmara (Camera-First HUD).
"""

from pathlib import Path
import sys
import time

import cv2
import joblib
import mediapipe as mp

from config import (
    ALPHABET_IMAGE_PATH,
    CAMERA_CAPTURE_HEIGHT,
    CAMERA_CAPTURE_WIDTH,
    CAMERA_INDEX,
    DEFAULT_TASK_MODEL_PATH,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    JOBLIB_MODEL_PATH,
    LGP_TASK_MODEL_PATH,
    MIN_DETECTION_CONFIDENCE,
    MIN_PRESENCE_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    NUM_HANDS,
    WINDOW_TITLE,
)
from feature_engineering import LandmarkSmoother, compute_hand_motion_speed
from lgp_classifier import predict_lgp_sign
from stabilizer import GestureStabilizer
from ui_renderer import LGPInterfaceRenderer


def create_recognizer(model_path: Path) -> mp.tasks.vision.GestureRecognizer:
    """Inicializa o MediaPipe GestureRecognizer em modo VIDEO."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Modelo MediaPipe '.task' nao encontrado em: {model_path}\n"
            "Copie 'gesture_recognizer.task' ou 'lgp_gesture_recognizer.task' para a pasta do projeto."
        )

    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=NUM_HANDS,
        min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    return mp.tasks.vision.GestureRecognizer.create_from_options(options)


def open_camera(camera_index: int = CAMERA_INDEX) -> cv2.VideoCapture:
    """Abre a webcam em resolução HD com fallback automático de backends no Windows."""
    backends = (
        [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        if sys.platform.startswith("win")
        else [cv2.CAP_ANY]
    )
    for backend in backends:
        cap = cv2.VideoCapture(camera_index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_CAPTURE_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_CAPTURE_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, 30)
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return cap
        cap.release()
    raise RuntimeError(f"Nao foi possivel abrir a camara no indice {camera_index}.")


def load_sklearn_model():
    """Carrega `lgp_model.joblib` se existir na pasta do projeto."""
    if JOBLIB_MODEL_PATH.is_file():
        return joblib.load(JOBLIB_MODEL_PATH)
    return None


def main() -> None:
    """Ciclo principal de deteção, estabilização e renderização da UI."""
    sklearn_model = load_sklearn_model()
    use_task_gestures = LGP_TASK_MODEL_PATH.is_file()
    task_model_path = (
        LGP_TASK_MODEL_PATH if use_task_gestures else DEFAULT_TASK_MODEL_PATH
    )

    if sklearn_model is not None:
        active_model_name = JOBLIB_MODEL_PATH.name
    elif use_task_gestures:
        active_model_name = LGP_TASK_MODEL_PATH.name
    else:
        active_model_name = "LGP 3D (A–Z)"

    camera = open_camera(CAMERA_INDEX)
    stabilizer = GestureStabilizer()
    smoother = LandmarkSmoother()
    renderer = LGPInterfaceRenderer(ALPHABET_IMAGE_PATH, active_model_name)

    spelled_text = ""
    prev_coords = None
    should_exit = False

    def handle_action(action: str) -> None:
        nonlocal spelled_text, should_exit
        if action == "space":
            spelled_text += " "
        elif action == "backspace":
            spelled_text = spelled_text[:-1]
        elif action == "clear":
            spelled_text = ""
            stabilizer.reset()
        elif action == "help":
            renderer.show_practice_help = not renderer.show_practice_help
        elif action == "exit":
            should_exit = True

    def on_mouse_event(event, x, y, _flags, _param) -> None:
        if event == cv2.EVENT_MOUSEMOVE:
            renderer.handle_mouse_move(x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            action = renderer.hit_test_button(x, y)
            if action:
                handle_action(action)

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, FRAME_WIDTH, FRAME_HEIGHT)
    cv2.setMouseCallback(WINDOW_TITLE, on_mouse_event)

    last_timestamp_ms = 0

    try:
        with create_recognizer(task_model_path) as recognizer:
            while not should_exit:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Falha ao ler frame da camara.")

                # Espelho horizontal para interação natural com o utilizador
                frame = cv2.flip(frame, 1)
                fh, fw = frame.shape[:2]
                aspect_ratio = fw / max(1, fh)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = time.monotonic_ns() // 1_000_000
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms

                result = recognizer.recognize_for_video(mp_image, timestamp_ms)
                hand_detected = bool(result.hand_landmarks)

                if hand_detected:
                    raw_landmarks = result.hand_landmarks[0]
                    hand_landmarks = smoother.smooth(raw_landmarks)
                    motion_speed, prev_coords = compute_hand_motion_speed(
                        prev_coords, hand_landmarks, aspect_ratio=aspect_ratio
                    )
                    raw_letter, confidence = predict_lgp_sign(
                        result,
                        0,
                        sklearn_model=sklearn_model,
                        use_task_gestures=use_task_gestures,
                        aspect_ratio=aspect_ratio,
                        smoothed_landmarks=hand_landmarks,
                    )
                else:
                    hand_landmarks = None
                    prev_coords = None
                    smoother.reset()
                    motion_speed = 0.0
                    raw_letter, confidence = "", 0.0

                stab_output = stabilizer.update(
                    hand_detected=hand_detected,
                    raw_letter=raw_letter,
                    confidence=confidence,
                    motion_speed=motion_speed,
                )

                if stab_output.committed_letter:
                    spelled_text += stab_output.committed_letter

                canvas = renderer.render(frame, hand_landmarks, stab_output, spelled_text)
                cv2.imshow(WINDOW_TITLE, canvas)

                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    handle_action("space")
                elif key in (8, 127):
                    handle_action("backspace")
                elif key in (ord("c"), ord("C")):
                    handle_action("clear")
                elif key in (ord("h"), ord("H")):
                    handle_action("help")
                elif (
                    key in (27, ord("/"))
                    or cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1
                ):
                    handle_action("exit")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
