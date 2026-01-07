# 新版代码结构 [mediapipe/tasks/python/vision/hand_landmarker.py]
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. 配置检测器
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,  # 视频模式自动优化追踪
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# 2. 创建检测器实例
with vision.HandLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)
    frame_timestamp_ms = 0  # 视频模式必须提供时间戳

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break

        frame_timestamp_ms += 1  # 递增时间戳（毫秒）

        # 3. 处理帧数据（自动处理格式转换）
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        # 绘制结果（只用 OpenCV 的 circle/line；骨架连接自行实现）
        # MediaPipe Hands 21 个关键点的标准连接关系
        HAND_CONNECTIONS = [
            # Thumb
            (0, 1), (1, 2), (2, 3), (3, 4),
            # Index
            (0, 5), (5, 6), (6, 7), (7, 8),
            # Middle
            (0, 9), (9, 10), (10, 11), (11, 12),
            # Ring
            (0, 13), (13, 14), (14, 15), (15, 16),
            # Pinky
            (0, 17), (17, 18), (18, 19), (19, 20),
            # Palm across (让骨架更像“掌骨”)
            (5, 9), (9, 13), (13, 17),
        ]

        if result.hand_landmarks:
            h, w = image.shape[:2]

            for hand_landmarks in result.hand_landmarks:
                # 先把 21 个点一次性转换成像素坐标，后面画线/画点都用它
                pts = []
                for landmark in hand_landmarks:
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    pts.append((x, y))

                # 画关节连线（骨架）
                for a, b in HAND_CONNECTIONS:
                    if a < len(pts) and b < len(pts):
                        cv2.line(image, pts[a], pts[b], (0, 255, 255), 2)

                # 画关键点
                for (x, y) in pts:
                    cv2.circle(image, (x, y), 5, (0, 255, 0), -1)

        cv2.imshow('MediaPipe Hands', image)
        if cv2.waitKey(5) & 0xFF == 27:
            break

    cap.release()
cv2.destroyAllWindows()
