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
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        # 绘制结果
        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                for landmark in hand_landmarks:
                    x = int(landmark.x * image.shape[1])
                    y = int(landmark.y * image.shape[0])
                    cv2.circle(image, (x, y), 5, (0, 255, 0), -1)

        cv2.imshow('MediaPipe Hands', image)
        if cv2.waitKey(5) & 0xFF == 27:
            break

    cap.release()
