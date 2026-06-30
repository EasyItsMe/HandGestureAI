import cv2
import mediapipe as mp
import pyautogui
import time

# ======================================
# MediaPipe
# ======================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ======================================
# Webcam
# ======================================

cap = cv2.VideoCapture(0)

screen_width, screen_height = pyautogui.size()

prev_time = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        h, w, c = frame.shape

        # Landmark Telunjuk
        index = hand_landmarks.landmark[8]

        x = int(index.x * w)
        y = int(index.y * h)

        # Gambar titik telunjuk
        cv2.circle(frame, (x, y), 12, (0, 255, 0), cv2.FILLED)

        # Mapping ke layar
        screen_x = int(index.x * screen_width)
        screen_y = int(index.y * screen_height)

        # Gerakkan mouse
        pyautogui.moveTo(screen_x, screen_y)

    current_time = time.time()

    fps = 1/(current_time-prev_time) if prev_time != 0 else 0

    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS : {int(fps)}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,0,0),
        2
    )

    cv2.imshow("Lesson 7 - Virtual Mouse", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()