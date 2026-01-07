import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 每个距离一个独立阈值（3D 归一化距离单位）。先全部给 0.1，后续你可以单独调。
TOUCH_THRESHOLDS = {
    # index
    "to_index_6": 0.1,
    "to_index_7": 0.1,
    "to_index_8": 0.1,
    # middle
    "to_middle_10": 0.1,
    "to_middle_11": 0.1,
    "to_middle_12": 0.1,
    # ring
    "to_ring_14": 0.1,
    "to_ring_15": 0.1,
    "to_ring_16": 0.1,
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


def overlay_touched_joints(image, touched_joint_indices):
    """在图像右上角显示触摸到的关节编号。"""
    if not touched_joint_indices:
        return

    text = "Touch: " + ",".join(map(str, touched_joint_indices))

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.9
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


def compute_thumb_to_finger_joint_distances_3d(hand_landmarks):
    """计算拇指指尖到（食指/中指/无名指）三个关节的 9 个三维距离。

    这里用 MediaPipe 返回的 (x, y, z) 归一化坐标直接算 3D 欧氏距离。
    输出单位是“归一化坐标单位”（不是像素，也不是厘米）。

    关节选择：每根手指取 3 个点：MCP、PIP、TIP。
    - 食指: 6(MCP), 7(PIP), 8(TIP)
    - 中指: 10(MCP), 11(PIP), 12(TIP)
    - 无名指: 14(MCP), 15(PIP), 16(TIP)
    拇指指尖：4(TIP)

    Args:
        hand_landmarks: 单只手的 21 个归一化关键点。

    Returns:
        dict[str, float]: 键为关系名，值为 3D 距离。
    """

    def to_xyz(idx):
        lm = hand_landmarks[idx]
        return (lm.x, lm.y, lm.z)

    thumb_tip = to_xyz(4)

    targets = {
        "index": [6, 7, 8],
        "middle": [10, 11, 12],
        "ring": [14, 15, 16],
    }

    out = {}
    for finger_name, joint_indices in targets.items():
        for idx in joint_indices:
            p = to_xyz(idx)
            out[f"to_{finger_name}_{idx}"] = _euclidean_3d(thumb_tip, p)

    return out


def print_thumb_distances(distances, hand_index=0):
    """把 9 个距离打印到命令行（3D 归一化距离）。"""
    # 固定输出顺序，方便你直接读取
    keys_order = [
        "to_index_6", "to_index_7", "to_index_8",
        "to_middle_10", "to_middle_11", "to_middle_12",
        "to_ring_14", "to_ring_15", "to_ring_16",
    ]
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

        # 距离打印：拇指指尖到（食指/中指/无名指）三个关节，共 9 个 3D 距离
        touched_all = []
        if result.hand_landmarks:
            for hi, hand_landmarks in enumerate(result.hand_landmarks):
                distances = compute_thumb_to_finger_joint_distances_3d(hand_landmarks)
                print_thumb_distances(distances, hand_index=hi)

                touched = detect_touched_joints(distances, TOUCH_THRESHOLDS)
                if touched:
                    touched_all.extend(touched)

        # 在右上角显示触摸到的关节编号
        overlay_touched_joints(image, sorted(set(touched_all)))

        # 绘制结果（只用 OpenCV 的 circle/line；骨架连接自行实现）
        draw_hand_landmarks(image, result.hand_landmarks)

        cv2.imshow('MediaPipe Hands', image)
        if cv2.waitKey(5) & 0xFF == 27:
            break

    cap.release()
cv2.destroyAllWindows()
