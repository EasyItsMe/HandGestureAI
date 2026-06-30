import cv2
import mediapipe as mp
import numpy as np
import time
import pygame

# ==========================================
# HandGestureAI Clone (Modified to Match Video)
# ==========================================

# ---------- Camera ----------
cap = cv2.VideoCapture(0)

# ---------- Sound ----------
pygame.mixer.init()

# Sesuaikan file audio dengan yang ada di asetmu
blur_sound = pygame.mixer.Sound("assets/sounds/blur.wav")
lawan_sound = pygame.mixer.Sound("assets/sounds/lawan.wav") 

CAM_WIDTH = 1280
CAM_HEIGHT = 720

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

# ---------- MediaPipe ----------
mpHands = mp.solutions.hands
hands = mpHands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)

drawer = mp.solutions.drawing_utils

# Mengubah style gambar landmark agar berwarna hijau cerah/cyan seperti di video
hand_landmark_style = drawer.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=2)
hand_connection_style = drawer.DrawingSpec(color=(0, 255, 128), thickness=3)

TIP_IDS = [4, 8, 12, 16, 20]

# ---------- Settings ----------
SHOW_LANDMARK = True  # Diubah ke True karena di video landmark-nya muncul

gesture = "NONE"
lastGesture = "NONE"

message = ""
mode_title = "NORMAL MODE"

# blur
blurStrength = 1
targetBlur = 1

# overlay
overlayAlpha = 0
targetOverlay = 0
overlayColor = (0, 0, 0) # Default hitam/dark overlay

# text
textAlpha = 0
targetText = 0

currentColor = (255, 255, 255)
font = cv2.FONT_HERSHEY_DUPLEX

# ==========================================
# FUNCTIONS
# ==========================================

def detectGesture(fingers):
    if fingers == [1, 1, 1, 1, 1]:
        return "OPEN"
    elif fingers == [0, 1, 1, 0, 0]:
        return "PEACE"
    elif fingers == [0, 0, 0, 0, 0]:
        return "FIST"
    return "NONE"

def lerp(current, target, speed):
    return current + (target - current) * speed

def drawText(frame, text, color, alpha):
    if alpha <= 0 or text == "":
        return

    overlay = frame.copy()
    scale = 2.2
    thickness = 6

    size = cv2.getTextSize(text, font, scale, thickness)[0]
    x = (frame.shape[1] - size[0]) // 2
    y = (frame.shape[0] + size[1]) // 2 # Di video teks utama cenderung agak ke tengah

    # Shadow (Hitam)
    cv2.putText(overlay, text, (x + 4, y + 4), font, scale, (0, 0, 0), thickness + 2)
    # Main Text
    cv2.putText(overlay, text, (x, y), font, scale, color, thickness)

    alpha_val = max(0, min(alpha, 255)) / 255.0
    cv2.addWeighted(overlay, alpha_val, frame, 1 - alpha_val, 0, frame)

def drawModeTitle(frame, title, color=(255, 255, 255)):
    # Menggambar judul mode di pojok kiri atas seperti di video
    cv2.putText(frame, title, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3, cv2.LINE_AA)

def blurFrame(frame, blur):
    blur = int(blur)
    if blur % 2 == 0:
        blur += 1
    if blur < 1:
        blur = 1
    return cv2.GaussianBlur(frame, (blur, blur), 0)

def drawDarkOverlay(frame, alpha, color=(0, 0, 0)):
    if alpha <= 0:
        return frame

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), color, -1)
    alpha_val = max(0, min(alpha, 255)) / 255.0
    return cv2.addWeighted(overlay, alpha_val, frame, 1 - alpha_val, 0)

def play_sound(sound):
    if not pygame.mixer.get_busy():
        sound.play()

# ==========================================
# MAIN LOOP
# ==========================================

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    gesture = "NONE"

    # ==========================
    # HAND DETECTION
    # ==========================
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        handLabel = results.multi_handedness[0].classification[0].label
        h, w, c = frame.shape
        lmList = []

        for lm in hand.landmark:
            x = int(lm.x * w)
            y = int(lm.y * h)
            lmList.append((x, y))

        fingers = []

        # THUMB
        if handLabel == "Right":
            if lmList[4][0] < lmList[3][0]:
                fingers.append(1)
            else:
                fingers.append(0)
        else:
            if lmList[4][0] > lmList[3][0]:
                fingers.append(1)
            else:
                fingers.append(0)

        # OTHER FINGERS
        for tip in [8, 12, 16, 20]:
            if lmList[tip][1] < lmList[tip - 2][1]:
                fingers.append(1)
            else:
                fingers.append(0)

        gesture = detectGesture(fingers)

        # DRAW LANDMARK
        if SHOW_LANDMARK:
            drawer.draw_landmarks(
                frame,
                hand,
                mpHands.HAND_CONNECTIONS,
                hand_landmark_style,
                hand_connection_style
            )

    # ==========================
    # GESTURE CHANGED & LOGIC
    # ==========================
    if gesture != lastGesture:
        # Hentikan audio yang sedang berjalan secara real-time saat gesture berubah atau hilang
        pygame.mixer.stop() 
        lastGesture = gesture

    if gesture == "OPEN":
        mode_title = "NORMAL MODE"
        message = "" 
        targetText = 0
        targetBlur = 1
        targetOverlay = 0

    elif gesture == "PEACE":
        play_sound(blur_sound)
        mode_title = "V SIGN DETECTED"
        message = "Foto kita blur"
        currentColor = (255, 255, 255) # Teks putih dengan shadow hitam di video

        targetText = 255
        targetBlur = 75  # Tingkat blur disesuaikan
        targetOverlay = 0

    elif gesture == "FIST":
        play_sound(lawan_sound)
        mode_title = "FIST DETECTED"
        message = "Saya Akan Lawan!!!"
        currentColor = (0, 0, 255) # Teks berwarna MERAH (BGR: Blue=0, Green=0, Red=255)

        targetText = 255
        targetBlur = 1
        targetOverlay = 140 # Kegelapan overlay saat kepalan tangan
        overlayColor = (20, 20, 20) # Efek agak gelap/hitam kemerahan samar

    else:
        # Jika tidak ada tangan / gesture NONE
        mode_title = "NORMAL MODE"
        targetText = 0
        targetBlur = 1
        targetOverlay = 0

    # ==========================
    # ANIMATION (LERP)
    # ==========================
    blurStrength = lerp(blurStrength, targetBlur, 0.15)
    overlayAlpha = lerp(overlayAlpha, targetOverlay, 0.12)
    textAlpha = lerp(textAlpha, targetText, 0.15)

    # Apply Efek Blur
    if blurStrength > 3:
        frame = blurFrame(frame, blurStrength)

    # Apply Efek Overlay Transparan
    frame = drawDarkOverlay(frame, overlayAlpha, overlayColor)

    # Draw Judul Mode di Pojok Kiri Atas
    if gesture == "PEACE":
        drawModeTitle(frame, mode_title, color=(0, 255, 255)) # Warna Kuning/Cyan di video
    elif gesture == "FIST":
        drawModeTitle(frame, mode_title, color=(0, 0, 255)) # Warna Merah di video
    else:
        drawModeTitle(frame, mode_title, color=(255, 255, 255))

    # Draw Teks Utama di Tengah
    drawText(frame, message, currentColor, textAlpha)

    # ==========================
    # SHOW WINDOW
    # ==========================
    cv2.imshow("HandGestureAI Clone", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or key == 27: # 'q' atau tombol ESC untuk keluar
        break

# ==========================================
# CLOSE
# ==========================================
cap.release()
cv2.destroyAllWindows()