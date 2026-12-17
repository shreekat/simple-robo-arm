

import math
import os
import time
import urllib.request

import cv2
import mediapipe as mp
import serial


# ---------------- CONFIGURATION ----------------

PORT = "COM3"
BAUD = 115200
CAMERA = 0
STABLE_FRAMES = 6

MODEL_FILE = "hand_landmarker.task"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/"
    "hand_landmarker.task"
)


# ---------------- DOWNLOAD MODEL ----------------

if not os.path.exists(MODEL_FILE):
    print("Downloading hand model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)


# ---------------- SERIAL CONNECTION ----------------

ser = None

try:
    ser = serial.Serial(
        PORT,
        BAUD,
        timeout=0.01,
        write_timeout=1
    )

    time.sleep(2)

    print("CONNECTED SUCCESSFULLY:", ser.name)

    while ser.in_waiting:
        message = ser.readline().decode(
            errors="replace"
        ).strip()

        if message:
            print("STM32:", message)

except serial.SerialException as e:
    print("SERIAL CONNECTION FAILED:", repr(e))
    print("Check FTDI, COM port and wiring.")


# ---------------- SEND COMMAND ----------------

def send(cmd):
    global ser

    if ser is None:
        print("WARNING: Serial disconnected. Cannot send", cmd)
        return

    try:
        ser.write((cmd + "\n").encode("ascii"))
        ser.flush()

        print("SENDING:", cmd)

    except serial.SerialException as e:
        print("SERIAL WRITE ERROR:", repr(e))

        try:
            ser.close()
        except Exception:
            pass

        ser = None


# ---------------- RECEIVE STM32 RESPONSE ----------------

def receive_serial():
    global ser

    if ser is None:
        return

    try:
        while ser.in_waiting:
            message = ser.readline().decode(
                "utf-8",
                errors="replace"
            ).strip()

            if message:
                print("BLUE PILL:", message)

    except serial.SerialException as e:
        print("SERIAL READ ERROR:", repr(e))

        try:
            ser.close()
        except Exception:
            pass

        ser = None


# ---------------- MEDIAPIPE SETUP ----------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_FILE
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

detector = HandLandmarker.create_from_options(options)


# ---------------- FINGER DETECTION ----------------

def dist(a, b):
    return math.hypot(
        a.x - b.x,
        a.y - b.y
    )


def count_fingers(lm):

    wrist = lm[0]
    count = 0

    # Four fingers
    for tip, pip in (
        (8, 6),
        (12, 10),
        (16, 14),
        (20, 18)
    ):

        if dist(lm[tip], wrist) > dist(lm[pip], wrist):
            count += 1

    # Thumb
    if dist(lm[4], lm[17]) > dist(lm[3], lm[17]):
        count += 1

    return count


def classify(lm):

    n = count_fingers(lm)

    if n >= 4:
        return "OPEN"

    if n <= 1:
        return "FIST"

    return None


# ---------------- WEBCAM ----------------

cap = cv2.VideoCapture(CAMERA)

if not cap.isOpened():

    print("ERROR: Could not open webcam.")

    send("STOP")

    detector.close()

    if ser:
        ser.close()

    raise SystemExit


# ---------------- CONTROL VARIABLES ----------------

candidate = None
stable = 0

arm_state = "STOPPED"

# Emergency stop remains active until a fist is detected
emergency_latched = False

start_time = time.monotonic()


print("\nHAND CONTROL STARTED")
print("---------------------------")
print("Open palm = START")
print("Closed fist = STOP")
print("Press S = EMERGENCY STOP")
print("Press Q = QUIT")
print("---------------------------\n")


# ---------------- MAIN LOOP ----------------

try:

    while True:

        ok, frame = cap.read()

        if not ok:
            print("ERROR: Cannot read webcam.")
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(
            (time.monotonic() - start_time) * 1000
        )

        result = detector.detect_for_video(
            mp_image,
            timestamp
        )

        gesture = None
        finger_count = 0

        # ---------------- DETECT HAND ----------------

        if result.hand_landmarks:

            lm = result.hand_landmarks[0]

            finger_count = count_fingers(lm)

            gesture = classify(lm)

            h, w = frame.shape[:2]

            for p in lm:

                cv2.circle(
                    frame,
                    (int(p.x * w), int(p.y * h)),
                    4,
                    (0, 255, 0),
                    -1
                )

        # ---------------- STABLE GESTURE ----------------

        if gesture == candidate:
            stable += 1

        else:
            candidate = gesture
            stable = 1

        if stable >= STABLE_FRAMES:

            # CLOSED FIST = STOP
            if candidate == "FIST":

                if arm_state != "STOPPED":
                    send("STOP")
                    arm_state = "STOPPED"

                # A fist releases the emergency lock
                emergency_latched = False

            # OPEN PALM = START
            elif (
                candidate == "OPEN"
                and arm_state != "RUNNING"
                and not emergency_latched
            ):

                send("START")
                arm_state = "RUNNING"

        # ---------------- RECEIVE ACK ----------------

        receive_serial()

        # ---------------- DISPLAY ----------------

        color = (
            (0, 200, 0)
            if arm_state == "RUNNING"
            else (0, 0, 255)
        )

        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Fingers: {finger_count}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"ARM: {arm_state}",
            (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        if emergency_latched:
            cv2.putText(
                frame,
                "EMERGENCY STOP - SHOW FIST TO RESET",
                (10, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2
            )

        cv2.putText(
            frame,
            "S = STOP | Q = QUIT",
            (10, frame.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )

        cv2.imshow(
            "Hand Gesture Servo Control",
            frame
        )

        # ---------------- KEYBOARD ----------------

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("s"), ord("S")):

            send("STOP")

            arm_state = "STOPPED"
            emergency_latched = True

            print("EMERGENCY STOP ACTIVATED")

        elif key in (ord("q"), ord("Q")):

            break


# ---------------- CLEANUP ----------------

finally:

    print("\nStopping system...")

    send("STOP")

    cap.release()

    cv2.destroyAllWindows()

    detector.close()

    if ser:
        ser.close()

    print("Python program closed.")
