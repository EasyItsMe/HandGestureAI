import cv2
import mediapipe as mp
import time

# Inisialisasi MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Membuka webcam
cap = cv2.VideoCapture(0)

prev_time = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    # Mirror supaya seperti kamera depan
    frame = cv2.flip(frame, 1)

    # Konversi BGR ke RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Deteksi tangan
    result = hands.process(rgb)

    # Jika ada tangan
    if result.multi_hand_landmarks:

        for hand_landmarks in result.multi_hand_landmarks:

            # Menggambar 21 titik dan garis
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # Hitung FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS : {int(fps)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.imshow("Lesson 2 - Hand Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()