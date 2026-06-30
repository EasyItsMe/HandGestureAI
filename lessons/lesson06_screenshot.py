import cv2
import mediapipe as mp
import time
import os

# ===========================
# MediaPipe
# ===========================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ===========================
# Webcam
# ===========================

cap = cv2.VideoCapture(0)

TIP_IDS = [4, 8, 12, 16, 20]

prev_time = 0

# Membuat folder screenshot jika belum ada
os.makedirs("screenshots", exist_ok=True)

last_capture = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    gesture = "UNKNOWN"

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]

        hand_label = results.multi_handedness[0].classification[0].label

        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        h, w, c = frame.shape

        landmark_list = []

        for lm in hand_landmarks.landmark:

            landmark_list.append(
                (
                    int(lm.x * w),
                    int(lm.y * h)
                )
            )

        fingers = []

        # ===========================
        # Jempol
        # ===========================

        if hand_label == "Right":

            fingers.append(
                1 if landmark_list[4][0] < landmark_list[3][0] else 0
            )

        else:

            fingers.append(
                1 if landmark_list[4][0] > landmark_list[3][0] else 0
            )

        # ===========================
        # Empat Jari
        # ===========================

        for tip in [8, 12, 16, 20]:

            if landmark_list[tip][1] < landmark_list[tip-2][1]:
                fingers.append(1)
            else:
                fingers.append(0)

        # ===========================
        # Gesture
        # ===========================

        if fingers == [0,1,1,0,0]:
            gesture = "PEACE"

        elif fingers == [0,0,0,0,0]:
            gesture = "FIST"

        elif fingers == [1,1,1,1,1]:
            gesture = "OPEN HAND"

        cv2.putText(
            frame,
            f"Gesture : {gesture}",
            (20,50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

        # ===========================
        # Screenshot
        # ===========================

        if gesture == "PEACE":

            current = time.time()

            if current - last_capture > 2:

                filename = f"screenshots/{int(current)}.png"

                cv2.imwrite(filename, frame)

                print("Screenshot:", filename)

                last_capture = current

    # ===========================
    # FPS
    # ===========================

    current_time = time.time()

    fps = 1/(current_time-prev_time) if prev_time !=0 else 0

    prev_time=current_time

    cv2.putText(
        frame,
        f"FPS : {int(fps)}",
        (20,90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,0,0),
        2
    )

    cv2.imshow("Lesson 6 - Screenshot", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()