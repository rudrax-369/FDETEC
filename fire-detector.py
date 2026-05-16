import cv2
import numpy as np
import time
import threading

from collections import deque
from datetime import datetime
from playsound import playsound


# =====================================
# CCTV CONFIG
# =====================================
NVR_IP = "192.168.1.245"

USERNAME = "admin"
PASSWORD = "admin123"

TOTAL_CAMERAS = 4

SUBTYPE = 0


# =====================================
# DETECTION CONFIG
# =====================================
MIN_FIRE_AREA = 500

HISTORY_SIZE = 12

CONFIRMATION_FRAMES = 8

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720


# =====================================
# GLOBAL STATE
# =====================================
current_camera = 1

camera = None

prev_gray = None

fire_history = deque(
    maxlen=HISTORY_SIZE
)

fps = 0

prev_time = time.time()

last_switch_time = 0

last_retry = 0

alarm_active = False


# =====================================
# RTSP
# =====================================
def get_rtsp(channel):

    return (
        f"rtsp://{USERNAME}:{PASSWORD}"
        f"@{NVR_IP}:554"
        f"/cam/realmonitor?"
        f"channel={channel}&subtype={SUBTYPE}"
    )


def open_camera(channel):

    print(f"\nConnecting camera {channel}")

    url = get_rtsp(channel)

    print(url)

    cap = cv2.VideoCapture(
        url,
        cv2.CAP_FFMPEG
    )

    cap.set(
        cv2.CAP_PROP_BUFFERSIZE,
        1
    )

    if not cap.isOpened():

        print("FAILED")

        return None

    ret, frame = cap.read()

    if not ret:

        print("NO FRAMES")

        cap.release()

        return None

    print("CONNECTED")

    return cap


def switch_camera(channel):

    global camera
    global current_camera
    global last_switch_time
    global prev_gray

    if time.time() - last_switch_time < 0.5:
        return

    last_switch_time = time.time()

    if camera:
        camera.release()

    fire_history.clear()

    prev_gray = None

    current_camera = channel

    camera = open_camera(
        channel
    )


# =====================================
# ALARM
# =====================================
def alarm_worker():

    global alarm_active

    while alarm_active:

        try:

            playsound(
                "alarm-sound.mp3"
            )

        except:

            pass


def start_alarm():

    global alarm_active

    if alarm_active:
        return

    print("ALARM ON")

    alarm_active = True

    threading.Thread(
        target=alarm_worker,
        daemon=True
    ).start()


def stop_alarm():

    global alarm_active

    if not alarm_active:
        return

    print("ALARM OFF")

    alarm_active = False


# =====================================
# FIRE DETECTION
# =====================================
def detect_fire(frame):

    global prev_gray

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    lower_fire = np.array(
        [0, 100, 150]
    )

    upper_fire = np.array(
        [35, 255, 255]
    )

    color_mask = cv2.inRange(
        hsv,
        lower_fire,
        upper_fire
    )


    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )


    if prev_gray is None:

        prev_gray = gray

        return False, 0, None


    frame_diff = cv2.absdiff(
        gray,
        prev_gray
    )

    prev_gray = gray


    motion_mask = cv2.threshold(
        frame_diff,
        25,
        255,
        cv2.THRESH_BINARY
    )[1]


    combined = cv2.bitwise_and(
        color_mask,
        motion_mask
    )


    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    combined = cv2.morphologyEx(
        combined,
        cv2.MORPH_OPEN,
        kernel
    )


    contours, _ = cv2.findContours(
        combined,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )


    best_box = None

    best_score = 0


    for cnt in contours:

        area = cv2.contourArea(
            cnt
        )

        if area < MIN_FIRE_AREA:
            continue


        perimeter = cv2.arcLength(
            cnt,
            True
        )

        if perimeter == 0:
            continue


        irregularity = (
            perimeter * perimeter
        ) / area


        if irregularity < 20:
            continue


        x, y, w, h = cv2.boundingRect(
            cnt
        )


        ratio = w / float(h)

        if ratio > 2.5:
            continue


        score = int(
            area / 20
        )


        if score > best_score:

            best_score = score

            best_box = (
                x,
                y,
                w,
                h
            )


    confidence = min(
        best_score,
        100
    )


    fire_now = (

        best_box is not None

    )


    return (

        fire_now,

        confidence,

        best_box

    )


# =====================================
# UI
# =====================================
def offline_screen():

    frame = np.zeros(
        (
            FRAME_HEIGHT,
            FRAME_WIDTH,
            3
        ),
        dtype=np.uint8
    )

    cv2.putText(
        frame,
        f"CAMERA {current_camera} OFFLINE",
        (300, 350),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (0, 0, 255),
        3
    )

    return frame


def draw_ui(
    frame,
    fire,
    confidence,
    bbox
):

    global fps

    color = (

        (0, 0, 255)

        if fire

        else

        (0, 255, 0)

    )


    status = (

        "FIRE"

        if fire

        else

        "SAFE"

    )


    cv2.putText(
        frame,
        f"CAM {current_camera}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )


    cv2.putText(
        frame,
        f"{status} {confidence}%",
        (250, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )


    cv2.putText(
        frame,
        f"FPS {fps}",
        (550, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )


    if fire and bbox:

        x, y, w, h = bbox

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            color,
            3
        )


    return frame


# =====================================
# START
# =====================================
switch_camera(1)


# =====================================
# LOOP
# =====================================
while True:

    if camera is None:

        frame = offline_screen()

    else:

        ret, frame = camera.read()

        if not ret:

            if time.time() - last_retry > 3:

                last_retry = time.time()

                print(
                    "Reconnecting..."
                )

                camera.release()

                camera = open_camera(
                    current_camera
                )

            frame = offline_screen()

        else:

            frame = cv2.resize(
                frame,
                (
                    FRAME_WIDTH,
                    FRAME_HEIGHT
                )
            )


            fire_now, confidence, bbox = detect_fire(
                frame
            )


            fire_history.append(
                fire_now
            )


            confirmed_fire = (

                sum(
                    fire_history
                )

                >=

                CONFIRMATION_FRAMES

            )


            if confirmed_fire:

                start_alarm()

            else:

                stop_alarm()


            now = time.time()

            delta = max(
                now - prev_time,
                0.001
            )

            fps = int(
                1 / delta
            )

            prev_time = now


            frame = draw_ui(

                frame,

                confirmed_fire,

                confidence,

                bbox

            )


    cv2.imshow(
        "AI Fire Detection",
        frame
    )


    key = cv2.waitKey(
        1
    ) & 0xFF


    if key == ord("q"):
        break


    elif key == ord("r"):

        switch_camera(
            current_camera
        )


    elif key == ord("s"):

        filename = (

            f"snapshot_"

            f"{current_camera}_"

            f"{datetime.now().strftime('%H%M%S')}.jpg"

        )

        cv2.imwrite(
            filename,
            frame
        )

        print(
            filename,
            "saved"
        )


    elif key == 32:

        next_cam = current_camera + 1

        if next_cam > TOTAL_CAMERAS:
            next_cam = 1

        switch_camera(
            next_cam
        )


    elif key in [

        ord("1"),
        ord("2"),
        ord("3"),
        ord("4")

    ]:

        switch_camera(
            int(
                chr(key)
            )
        )


stop_alarm()

if camera:
    camera.release()

cv2.destroyAllWindows()