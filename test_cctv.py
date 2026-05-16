import cv2
import os

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"


USERNAME = "admin"
PASSWORD = "admin123"

NVR_IP = "192.168.1.245"


RTSP_URL = (
    f"rtsp://{USERNAME}:{PASSWORD}"
    f"@{NVR_IP}:554"
    f"/cam/realmonitor?channel=1&subtype=0"
)


print("Connecting...")
print(RTSP_URL)


cap = cv2.VideoCapture(
    RTSP_URL,
    cv2.CAP_FFMPEG
)


if not cap.isOpened():

    print("FAILED")
    exit()


print("CONNECTED")


while True:

    ret, frame = cap.read()

    if not ret:

        print("NO FRAME")
        break

    cv2.imshow(
        "CP PLUS TEST",
        frame
    )

    if cv2.waitKey(1) == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()