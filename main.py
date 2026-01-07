import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 每个距离一个独立阈值（3D 归一化距离单位）。先全部给 0.1，后续你可以单独调。
TOUCH_THRESHOLDS = {
    "to_index_8": 0.55,
    "to_middle_12": 0.55,
    "to_ring_16": 0.55,
}


def detect_touched_joints(distances, thresholds):
    """根据距离与阈值判断触摸，返回被触摸的关节编号列表。"""
    touched = []
    for key, dist in distances.items():
        thr = thresholds.get(key)
        if thr is None:
            continue
        if dist < thr:
            # key 形如 to_index_6 / to_middle_12
            try:
                joint_idx = int(key.rsplit("_", 1)[-1])
                touched.append(joint_idx)
            except ValueError:
                # 忽略无法解析的 key
                pass
    return sorted(set(touched))


def detect_closest_touched_joint(distances, thresholds):
    """从多个候选里只选“最接近”的触摸点。

    Returns:
        tuple[int | None, float | None]: (joint_index, distance)
        - 若没有任何距离低于各自阈值，返回 (None, None)
    """

    best_key = None
    best_dist = None
    for key, dist in distances.items():
        thr = thresholds.get(key)
        if thr is None:
            continue
        if dist < thr and (best_dist is None or dist < best_dist):
            best_key = key
            best_dist = dist

    if best_key is None:
        return None, None

    try:
        joint_idx = int(best_key.rsplit("_", 1)[-1])
    except ValueError:
        return None, None

    return joint_idx, best_dist


def overlay_touched_joints(image, touched_joint_indices):
    """在图像右上角显示触摸到的关节编号。"""
    if not touched_joint_indices:
        return

    text = "Touch: " + ",".join(map(str, touched_joint_indices))

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.5
    thickness = 2

    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    margin = 10
    x = max(margin, image.shape[1] - text_w - margin)
    y = margin + text_h

    # 先画一个半透明背景块（纯 OpenCV 实现）
    pad = 6
    x1, y1 = x - pad, y - text_h - pad
    x2, y2 = x + text_w + pad, y + baseline + pad
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.shape[1] - 1, x2), min(image.shape[0] - 1, y2)

    overlay = image.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    alpha = 0.45
    image[:] = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

    # 再画文字
    cv2.putText(image, text, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _euclidean_3d(p1, p2):
    dx = float(p1[0] - p2[0])
    dy = float(p1[1] - p2[1])
    dz = float(p1[2] - p2[2])
    return (dx * dx + dy * dy + dz * dz) ** 0.5


def _hand_size_scale(hand_landmarks):
    """估计手的“尺度”（用于归一化距离），让阈值不随远近变化。

    选用 wrist(0) 到 middle_mcp(9) 的 3D 距离作为尺度：
    - 相对稳定，不太受手指张合影响
    - 随手靠近/远离镜头会同比例变化

    Returns:
        float: 尺度值；极端情况下返回一个很小的正数避免除零。
    """

    wrist = hand_landmarks[0]
    middle_mcp = hand_landmarks[9]
    scale = _euclidean_3d((wrist.x, wrist.y, wrist.z), (middle_mcp.x, middle_mcp.y, middle_mcp.z))
    return max(scale, 1e-6)


def compute_thumb_to_finger_tip_distances_3d(hand_landmarks, *, normalize_by_hand_size=True):
    """计算拇指指尖到（食指/中指/无名指）指尖的 3 个三维距离。

    默认会按“手的大小”做归一化：distance / hand_scale。
    这样同样的手势，手离镜头远近变化时，输出更稳定，阈值也更好调。

    用 MediaPipe 返回的 (x, y, z) 归一化坐标直接算 3D 欧氏距离。

    点位：
    - 拇指指尖：4
    - 食指指尖：8
    - 中指指尖：12
    - 无名指指尖：16

    Returns:
        dict[str, float]:
            to_index_8 / to_middle_12 / to_ring_16 三个键的距离。
            若 normalize_by_hand_size=True，则是“按手大小归一化后”的无量纲值。
    """

    def to_xyz(idx):
        lm = hand_landmarks[idx]
        return (lm.x, lm.y, lm.z)

    thumb_tip = to_xyz(4)

    targets = {
        "index": 8,
        "middle": 12,
        "ring": 16,
    }

    scale = _hand_size_scale(hand_landmarks) if normalize_by_hand_size else 1.0

    out = {}
    for finger_name, idx in targets.items():
        raw_dist = _euclidean_3d(thumb_tip, to_xyz(idx))
        out[f"to_{finger_name}_{idx}"] = raw_dist / scale

    return out


def print_thumb_distances(distances, hand_index=0):
    """把 3 个距离打印到命令行（默认：按手大小归一化后的无量纲距离）。"""
    keys_order = ["to_index_8", "to_middle_12", "to_ring_16"]
    parts = [f"{k}={distances[k]:.4f}" for k in keys_order if k in distances]
    print(f"[hand {hand_index}] " + ", ".join(parts))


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

        # 距离打印：拇指指尖到（食指/中指/无名指）指尖，共 3 个 3D 距离
        touched_all = []
        if result.hand_landmarks:
            for hi, hand_landmarks in enumerate(result.hand_landmarks):
                distances = compute_thumb_to_finger_tip_distances_3d(hand_landmarks)
                print_thumb_distances(distances, hand_index=hi)

                # 只显示最接近（距离最小）且满足阈值的那个
                joint_idx, _ = detect_closest_touched_joint(distances, TOUCH_THRESHOLDS)
                if joint_idx is not None:
                    touched_all.append(joint_idx)

        # 在右上角显示触摸到的关节编号（只会显示一个：最接近的那个）
        overlay_touched_joints(image, sorted(set(touched_all)))

        # 绘制结果（只用 OpenCV 的 circle/line；骨架连接自行实现）
        draw_hand_landmarks(image, result.hand_landmarks)

        cv2.imshow('MediaPipe Hands', image)
        if cv2.waitKey(5) & 0xFF == 27:
            break

    cap.release()
cv2.destroyAllWindows()
