import cv2
import time

# Membuka webcam
cap = cv2.VideoCapture(0)

# Mengecek apakah webcam berhasil dibuka
if not cap.isOpened():
    print("❌ Webcam tidak dapat dibuka.")
    exit()

# Variabel untuk menghitung FPS
prev_time = 0

print("✅ Webcam berhasil dibuka.")
print("Tekan tombol Q untuk keluar.")

while True:

    # Mengambil satu frame dari webcam
    ret, frame = cap.read()

    if not ret:
        print("❌ Gagal membaca frame.")
        break

    # Mengambil ukuran frame
    tinggi, lebar, channel = frame.shape

    # Menghitung FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
    prev_time = current_time

    # Menampilkan informasi di layar
    cv2.putText(
        frame,
        f"Resolusi : {lebar} x {tinggi}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"FPS : {int(fps)}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    cv2.putText(
        frame,
        "Hello Zee!",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    # Menampilkan webcam
    cv2.imshow("Hand Gesture AI - Lesson 1", frame)

    # Keluar jika tombol Q ditekan
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Menutup webcam
cap.release()
cv2.destroyAllWindows()