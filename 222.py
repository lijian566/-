import cv2
'import numpy as np'

# ===================== 1. 配置参数（可根据园区场景调整）=====================
# 已修改为你指定的视频路径
VIDEO_PATH = r"D:\app\pycharm\工程代码\非法闯入检测\sp1.mp4"
USE_ROI = True                     # 是否启用围栏ROI限定
MIN_AREA = 500                     # 最小目标面积（过滤小杂物/噪点）
MAX_AREA = 50000                   # 最大目标面积（过滤大面积光影）
ASPECT_RATIO_MIN = 0.2             # 行人最小宽高比
ASPECT_RATIO_MAX = 3.0             # 行人最大宽高比

# 园区周界围栏ROI坐标 (x1, y1, x2, y2) → 根据实际视频手动调整
ROI = (100, 80, 1180, 600)

# ===================== 2. 初始化背景建模与形态学核 =====================
# 混合高斯背景建模器（MOG2）
bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=500,       # 背景学习帧数
    varThreshold=40,   # 前景阈值（越小越灵敏）
    detectShadows=True # 开启阴影检测
)

# 增强MOG2参数，适配园区复杂光照
bg_subtractor.setVarThreshold(55)  # 提高阈值，降低灵敏度，抵抗光影扰动
bg_subtractor.setComplexityReductionThreshold(0.05) # 优化背景模型复杂度，减少误检

# 形态学操作核
kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4))   # 开运算核
kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)) # 闭运算核

# ===================== 3. 视频读取与实时检测 =====================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("视频打开失败！请检查路径是否正确：", VIDEO_PATH)
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break  # 视频结束退出

    # 1. 提取ROI围栏区域（核心：只检测周界围栏）
    x1, y1, x2, y2 = ROI
    if USE_ROI:
        roi_frame = frame[y1:y2, x1:x2].copy()
    else:
        roi_frame = frame.copy()

    # 2. 混合高斯背景建模 → 获取前景掩码
    fg_mask = bg_subtractor.apply(roi_frame)

    # 3. 去除阴影（MOG2会将阴影标记为灰色127，直接置0）
    fg_mask[fg_mask == 127] = 0

    # 4. 形态学优化 → 消除噪点/光影扰动，填充目标空洞
    # 开运算：先腐蚀后膨胀 → 去除小噪点、光影、杂草扰动
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel_open)
    # 闭运算：先膨胀后腐蚀 → 填充行人轮廓内部空洞
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_close)

    # 5. 轮廓检测 → 区分行人/杂物/光影
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    intruder_flag = False  # 闯入标记

    for cnt in contours:
        # 计算轮廓面积
        area = cv2.contourArea(cnt)
        if area < MIN_AREA or area > MAX_AREA:
            continue  # 过滤小杂物、大面积光影

        # 计算外接矩形 → 宽高比过滤（行人宽高比在0.5-2.0之间）
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / float(h)
        if not (ASPECT_RATIO_MIN < aspect_ratio < ASPECT_RATIO_MAX):
            continue  # 过滤长条杂草、圆形光影

        # 6. 确认有效闯入目标 → 绘制矩形框
        intruder_flag = True
        if USE_ROI:
            # ROI坐标映射回原图
            cv2.rectangle(frame, (x1+x, y1+y), (x1+x+w, y1+y+h), (0, 0, 255), 2)
            cv2.putText(frame, "Intruder!", (x1+x, y1+y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(frame, "Intruder!", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # 绘制ROI围栏区域（蓝色框）
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.putText(frame, "Perimeter Fence ROI", (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # 状态显示
    if intruder_flag:
        cv2.putText(frame, "WARNING: Illegal Intrusion!", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    else:
        cv2.putText(frame, "Status: Safe", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # 实时显示效果
    cv2.imshow("Park Perimeter Intrusion Detection", frame)
    cv2.imshow("Foreground Mask (Optimized)", fg_mask)

    # 按Q退出
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()