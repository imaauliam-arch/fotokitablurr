
import cv2
import mediapipe as mp
import time
from collections import deque, Counter

# ==========================================
# PENGATURAN KAMERA
# ==========================================

CAMERA_INDEX = 0
BLUR_MAX = 35
blur_strength = 0.0

# ==========================================
# DETEKSI JARI
# ==========================================

def finger_extended(lm, tip, pip):
    return lm[tip].y < lm[pip].y


def detect_peace(lm):
    index = finger_extended(lm, 8, 6)
    middle = finger_extended(lm, 12, 10)
    ring = finger_extended(lm, 16, 14)
    pinky = finger_extended(lm, 20, 18)

    return (
        index
        and middle
        and not ring
        and not pinky
    )


# ==========================================
# EFEK BLUR
# ==========================================

def apply_blur(frame, strength):
    if strength <= 0:
        return frame

    # Kernel blur harus ganjil
    kernel = int(1 + strength * 50)

    if kernel % 2 == 0:
        kernel += 1

    blurred = cv2.GaussianBlur(
        frame,
        (kernel, kernel),
        0
    )

    return blurred


# ==========================================
# PROGRAM UTAMA
# ==========================================

def main():
    global blur_strength

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Kamera tidak dapat dibuka.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path="hand_landmarker.task"
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    history = deque(maxlen=5)
    start = time.time()

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(
            options
        ) as detector:

            while True:
                success, frame = cap.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = int(
                    (time.time() - start) * 1000
                )

                result = detector.detect_for_video(
                    mp_image,
                    timestamp
                )

                hands = result.hand_landmarks or []

                gesture = False

                if hands:
                    gesture = detect_peace(hands[0])

                history.append(gesture)

                active = (
                    Counter(history).most_common(1)[0][0]
                    if history else False
                )

                # Blur bertambah dan berkurang perlahan
                if active:
                    blur_strength = min(
                        blur_strength + 0.035,
                        1.0
                    )
                else:
                    blur_strength = max(
                        blur_strength - 0.035,
                        0.0
                    )

                frame = apply_blur(
                    frame,
                    blur_strength
                )

                # Informasi status
                if active:
                    label = "PEACE SIGN - BLUR ON"
                else:
                    label = "SHOW PEACE SIGN"

                cv2.putText(
                    frame,
                    label,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

                cv2.imshow(
                    "Peace Sign Blur Camera",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
