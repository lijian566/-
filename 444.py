import cv2
'import numpy as np'

# ===================== 1. 配置参数（兼容行人+低空无人机）=====================
VIDEO_PATH = r"D:\app\pycharm\工程代码\非法闯入检测\malasong.mp4"
USE_ROI = True
MIN_AREA = 200       # 改小：适配小体积无人机
MAX_AREA = 50000
# 拆分两类：行人、无人机
# 行人竖型
PERSON_RATIO_MIN = 0.2
PERSON_RATIO_MAX = 3.0
# 无人机扁平横型
DRONE_RATIO_MIN = 2.5
DRONE_RATIO_MAX = 12.0

ROI = (90, 90, 1150, 620)

# ===================== 2. 初始化背景建模与形态学核 =====================
bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=40,
    detectShadows=True
)
bg_subtractor.setVarThreshold(55)
bg_subtractor.setComplexityReductionThreshold(0.05)

kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4))
kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

# ===================== 3. 视频读取 =====================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("视频打开失败！", VIDEO_PATH)
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    x1, y1, x2, y2 = ROI
    if USE_ROI:
        roi_frame = frame[y1:y2, x1:x2].copy()
    else:
        roi_frame = frame.copy()

    fg_mask = bg_subtractor.apply(roi_frame)
    fg_mask[fg_mask == 127] = 0

    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel_open)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_close)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    intruder_flag = False

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA or area > MAX_AREA:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / float(h)

        # 满足【行人 或 无人机】任意一种就报警
        is_person = (PERSON_RATIO_MIN < aspect_ratio < PERSON_RATIO_MAX)
        is_drone = (DRONE_RATIO_MIN < aspect_ratio < DRONE_RATIO_MAX)
        if not (is_person or is_drone):
            continue

        intruder_flag = True
        # 颜色区分：行人红框，无人机黄框
        if is_person:
            color = (0,0,255)
            text = "Person!"
        else:
            color = (0,255,255)
            text = "Drone!"

        if USE_ROI:
            cv2.rectangle(frame, (x1+x, y1+y), (x1+x+w, y1+y+h), color, 2)
            cv2.putText(frame, text, (x1+x, y1+y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        else:
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # ROI蓝框
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.putText(frame, "Perimeter Fence ROI", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

    if intruder_flag:
        cv2.putText(frame, "WARNING: Illegal Intrusion!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
    else:
        cv2.putText(frame, "Status: Safe", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Park Perimeter Intrusion Detection", frame)
    cv2.imshow("Foreground Mask (Optimized)", fg_mask)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()