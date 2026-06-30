import cv2
import mediapipe as mp
import time

# ==============================
# Inisialisasi MediaPipe
# ==============================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ==============================
# Membuka Webcam
# ==============================
cap = cv2.VideoCapture(0)

prev_time = 0

# Landmark ujung jari
TIP_IDS = [4, 8, 12, 16, 20]

while True:

    success, frame = cap.read()

    if not success:
        break

    # Mirror seperti kamera depan
    frame = cv2.flip(frame, 1)

    # Konversi BGR ke RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Proses AI
    results = hands.process(rgb)

    total_fingers = 0

    if results.multi_hand_landmarks:

        # Ambil satu tangan saja
        hand_landmarks = results.multi_hand_landmarks[0]

        # Left / Right Hand
        hand_label = results.multi_handedness[0].classification[0].label

        # Gambar landmark
        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        h, w, c = frame.shape

        landmark_list = []

        # Simpan semua koordinat landmark
        for lm in hand_landmarks.landmark:

            x = int(lm.x * w)
            y = int(lm.y * h)

            landmark_list.append((x, y))

        fingers = []

        # ==============================
        # Deteksi Jempol
        # ==============================
        if hand_label == "Right":

            if landmark_list[4][0] < landmark_list[3][0]:
                fingers.append(1)
            else:
                fingers.append(0)

        else:

            if landmark_list[4][0] > landmark_list[3][0]:
                fingers.append(1)
            else:
                fingers.append(0)

        # ==============================
        # Deteksi 4 jari lainnya
        # ==============================
        for tip in [8, 12, 16, 20]:

            if landmark_list[tip][1] < landmark_list[tip - 2][1]:
                fingers.append(1)
            else:
                fingers.append(0)

        total_fingers = fingers.count(1)

        # ==============================
        # Warna berdasarkan jumlah jari
        # ==============================
        if total_fingers == 0:
            color = (0, 0, 255)      # Merah
        elif total_fingers == 5:
            color = (0, 255, 0)      # Hijau
        else:
            color = (0, 255, 255)    # Kuning

        cv2.putText(
            frame,
            f"Fingers : {total_fingers}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            3
        )

        cv2.putText(
            frame,
            f"Hand : {hand_label}",
            (20, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

    # ==============================
    # Hitung FPS
    # ==============================
    current_time = time.time()

    fps = 1 / (current_time - prev_time) if prev_time != 0 else 0

    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS : {int(fps)}",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    # ==============================
    # Tampilkan Webcam
    # ==============================
    cv2.imshow("Lesson 4 - Finger Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()