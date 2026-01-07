import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def draw_hand_landmarks(
    image,
    hand_landmarks_list,
    point_color=(0, 255, 0),
    line_color=(0, 255, 255),
    point_radius=5,
    line_thickness=2,
):
    """在 OpenCV BGR 图像上绘制手部关键点与骨架线（只用 cv2.circle/cv2.line）。

    Args:
        image: OpenCV BGR 图像（会被原地修改）。
        hand_landmarks_list: result.hand_landmarks（每只手是 21 个归一化坐标点）。
        point_color: 关键点颜色（BGR）。
        line_color: 骨架线颜色（BGR）。
        point_radius: 点半径。
        line_thickness: 线宽。
    """

    if not hand_landmarks_list:
        return

    h, w = image.shape[:2]

    # MediaPipe Hands 21 个关键点的标准连接关系
    hand_connections = [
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

    for hand_landmarks in hand_landmarks_list:
        # 先把 21 个点一次性转换成像素坐标，后面画线/画点都用它
        pts = []
        for lm in hand_landmarks:
            x = int(lm.x * w)
            y = int(lm.y * h)
            pts.append((x, y))

        # 画关节连线（骨架）
        for a, b in hand_connections:
            if a < len(pts) and b < len(pts):
                cv2.line(image, pts[a], pts[b], line_color, line_thickness)

        # 画关键点
        for (x, y) in pts:
            cv2.circle(image, (x, y), point_radius, point_color, -1)


# 1. 配置检测器
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,  # 视频模式自动优化追踪
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# 2. 创建检测器实例
with vision.HandLandmarker.create_from_options(options) as landmarker:
    # 处理摄像头输入
    cap = cv2.VideoCapture(0)
    # 设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cv2.namedWindow('MediaPipe Hands', cv2.WINDOW_NORMAL)

    frame_timestamp_ms = 0  # 视频模式必须提供时间戳

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break

        # 镜像
        image = cv2.flip(image, -1)
        frame_timestamp_ms += 1  # 递增时间戳（毫秒）

        # 3. 处理帧数据（自动处理格式转换）
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        # 绘制结果（只用 OpenCV 的 circle/line；骨架连接自行实现）
        draw_hand_landmarks(image, result.hand_landmarks)

        cv2.imshow('MediaPipe Hands', image)
        if cv2.waitKey(5) & 0xFF == 27:
            break

    cap.release()
cv2.destroyAllWindows()
