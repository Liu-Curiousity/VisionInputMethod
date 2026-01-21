import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ===== Input Method (quaternary) config =====
# 触摸到哪个指尖 -> 哪个数字（食指/中指/无名指/小指）
FINGERTIP_TO_DIGIT = {
    8: 0,
    12: 1,
    16: 2,
    20: 3,
}

# 一段时间“无输入事件”（空闲）就提交当前字母
IME_IDLE_COMMIT_MS = 700

# 消抖：两次“按键记录”之间的最短间隔
IME_DEBOUNCE_MS = 180

# 松开后需要保持无触摸一小段时间才允许下一次按键
IME_RELEASE_GAP_MS = 80


class QuaternaryIME:
    """四进制(0/1/2/3)输入法：三位编码映射到字符。

    - 0/1/2/3 分别由触摸 食指/中指/无名指/小指 指尖产生
    - 三位编码（base-4）：000..333 共 64 种
    - 空闲时间作为字符分隔：超过 idle_commit_ms 没有“按键事件”就提交

    默认映射：
      - 000.. -> 按 value 递增映射：a-z(0-25), space(26), 0-9(27-36), . , ? !(37-41)
      - 333 -> Backspace

    这个类只依赖 (touched_joint_idx, now_ms)，与视觉检测/绘制解耦。
    """

    CODE_LEN = 3

    def __init__(
        self,
        idle_commit_ms=IME_IDLE_COMMIT_MS,
        debounce_ms=IME_DEBOUNCE_MS,
        release_gap_ms=IME_RELEASE_GAP_MS,
        fingertip_to_digit=None,
    ):
        self.idle_commit_ms = int(idle_commit_ms)
        self.debounce_ms = int(debounce_ms)
        self.release_gap_ms = int(release_gap_ms)
        self.fingertip_to_digit = dict(fingertip_to_digit or FINGERTIP_TO_DIGIT)

        self.text = ""  # 已提交文本
        self._digits = []

        self._last_input_ms = None
        self._last_press_ms = None
        self._last_key = None
        self._last_release_ms = None

    @property
    def pending_code(self):
        return "".join(str(d) for d in self._digits)

    def _digits_to_value(self, digits):
        if len(digits) != self.CODE_LEN:
            return None
        # base-4: d0*16 + d1*4 + d2
        return int(digits[0]) * 16 + int(digits[1]) * 4 + int(digits[2])

    def _code_to_action(self, digits):
        """Return (kind, payload).

        kind:
          - "char": payload is a single character
          - "backspace": payload is None
        """
        if len(digits) != self.CODE_LEN:
            return None, None

        # 333 reserved for backspace
        if digits == [3, 3, 3]:
            return "backspace", None

        value = self._digits_to_value(digits)
        if value is None:
            return None, None

        # Map 0..25 => a..z
        if 0 <= value < 26:
            return "char", chr(ord('a') + value)
        # 26 => space
        if value == 26:
            return "char", ' '
        # 27..36 => 0..9
        if 27 <= value <= 36:
            return "char", chr(ord('0') + (value - 27))
        # 37..41 => . , ? !
        punct = {
            37: '.',
            38: ',',
            39: '?',
            40: '!',
            41: ':',
        }
        if value in punct:
            return "char", punct[value]

        # others unused
        return None, None

    def _commit(self):
        if len(self._digits) != self.CODE_LEN:
            # 不足位：丢弃（避免长时间半个编码卡住）
            self._digits = []
            return None

        kind, payload = self._code_to_action(self._digits)
        self._digits = []

        if kind == "char" and payload is not None:
            self.text += payload
            return payload
        if kind == "backspace":
            if self.text:
                self.text = self.text[:-1]
            return "<BS>"

        return None

    def update(self, touched_joint_idx, now_ms):
        """更新状态机。

        Returns:
            dict: {"pressed": digit|None, "committed": str|None}
        """

        events = {"pressed": None, "committed": None}

        # idle commit
        if self._last_input_ms is not None and (now_ms - self._last_input_ms) >= self.idle_commit_ms:
            events["committed"] = self._commit()
            self._last_input_ms = None
            self._last_key = None

        # no touch -> release
        if touched_joint_idx is None:
            self._last_key = None
            self._last_release_ms = now_ms
            return events

        digit = self.fingertip_to_digit.get(int(touched_joint_idx))
        if digit is None:
            return events

        # require a short release gap
        if self._last_release_ms is not None and (now_ms - self._last_release_ms) < self.release_gap_ms:
            return events

        # same key held -> don't repeat
        key = int(touched_joint_idx)
        if self._last_key == key:
            return events

        # global debounce between presses
        if self._last_press_ms is not None and (now_ms - self._last_press_ms) < self.debounce_ms:
            return events

        # record digit
        if len(self._digits) < self.CODE_LEN:
            self._digits.append(int(digit))
            self._last_input_ms = now_ms
            self._last_press_ms = now_ms
            self._last_key = key
            events["pressed"] = int(digit)

        return events


def overlay_ime_status(image, ime: QuaternaryIME):
    """在左上角显示输入法状态（已输入文本 + 当前编码）。"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.5
    thickness = 3

    legend = "8=0 12=1 16=2 20=3 | 333=BS"

    lines = [
        f"Text: {ime.text}",
        f"Code(base4,len3): {ime.pending_code}",
        legend,
    ]

    x = 10
    y = 50

    for line in lines:
        (text_w, text_h), baseline = cv2.getTextSize(line, font, font_scale, thickness)
        pad = 6
        x1, y1 = x - pad, y - text_h - pad
        x2, y2 = x + text_w + pad, y + baseline + pad
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.shape[1] - 1, x2), min(image.shape[0] - 1, y2)
        overlay = image.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
        alpha = 0.45
        image[:] = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
        cv2.putText(image, line, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += int(58 * (font_scale / 1.5)) + 18


# 每个距离一个独立阈值（3D 归一化距离单位）。后续你可以单独调。
TOUCH_THRESHOLDS = {
    "to_index_8": 0.45,
    "to_middle_12": 0.45,
    "to_ring_16": 0.45,
    "to_pinky_20": 0.50,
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
    """计算拇指指尖到（食指/中指/无名指/小指）指尖的 4 个三维距离。

    默认会按“手的大小”做归一化：distance / hand_scale。
    这样同样的手势，手离镜头远近变化时，输出更稳定，阈值也更好调。

    点位：
    - 拇指指尖：4
    - 食指指尖：8
    - 中指指尖：12
    - 无名指指尖：16
    - 小指指尖：20

    Returns:
        dict[str, float]:
            to_index_8 / to_middle_12 / to_ring_16 / to_pinky_20 四个键的距离。
    """

    def to_xyz(idx):
        lm = hand_landmarks[idx]
        return (lm.x, lm.y, lm.z)

    thumb_tip = to_xyz(4)

    targets = {
        "index": 8,
        "middle": 12,
        "ring": 16,
        "pinky": 20,
    }

    scale = _hand_size_scale(hand_landmarks) if normalize_by_hand_size else 1.0

    out = {}
    for finger_name, idx in targets.items():
        raw_dist = _euclidean_3d(thumb_tip, to_xyz(idx))
        out[f"to_{finger_name}_{idx}"] = raw_dist / scale

    return out


def print_thumb_distances(distances, hand_index=0):
    """把距离打印到命令行（默认：按手大小归一化后的无量纲距离）。"""
    keys_order = ["to_index_8", "to_middle_12", "to_ring_16", "to_pinky_20"]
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
    cap = cv2.VideoCapture(1)
    # 设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cv2.namedWindow('MediaPipe Hands', cv2.WINDOW_NORMAL)

    frame_timestamp_ms = 0  # 视频模式必须提供时间戳

    # 输入法状态机（与手势检测解耦）
    ime = QuaternaryIME()

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break

        # 镜像
        # image = cv2.flip(image, -1)

        # VIDEO 模式要求时间戳单调递增，优先用摄像头提供的毫秒时间戳
        ts = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        if ts > frame_timestamp_ms:
            frame_timestamp_ms = ts
        else:
            frame_timestamp_ms += 1

        # 3. 处理帧数据（自动处理格式转换）
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        # 距离打印：拇指指尖到（食指/中指/无名指/小指）指尖，共 4 个 3D 距离
        touched_joint = None
        if result.hand_landmarks:
            for hi, hand_landmarks in enumerate(result.hand_landmarks):
                distances = compute_thumb_to_finger_tip_distances_3d(hand_landmarks)
                print_thumb_distances(distances, hand_index=hi)

                # 只取最接近（距离最小）且满足阈值的那个
                joint_idx, _ = detect_closest_touched_joint(distances, TOUCH_THRESHOLDS)
                if joint_idx is not None:
                    touched_joint = joint_idx

        # 输入法更新：把“当前触摸到的哪个指尖”喂给状态机
        ime.update(touched_joint, frame_timestamp_ms)

        # 在右上角显示触摸到的关节编号（只会显示一个：最接近的那个）
        overlay_touched_joints(image, [touched_joint] if touched_joint is not None else [])

        # 在左上角显示输入法状态（已输入文本 + 当前编码）
        overlay_ime_status(image, ime)

        # 绘制结果（只用 OpenCV 的 circle/line；骨架连接自行实现）
        draw_hand_landmarks(image, result.hand_landmarks)

        cv2.imshow('MediaPipe Hands', image)
        # 读取键盘按键：支持 ESC 退出，按 'c' 或 'C' 清除已输入文本并重置 pending 状态
        key = cv2.waitKey(5) & 0xFF
        if key == 27:  # ESC
            break
        elif key == ord('c') or key == ord('C'):
            # 清除已提交文本与未提交的编码，并重置状态机内部计时，避免残留影响
            try:
                ime.text = ""
                ime._digits = []
                ime._last_input_ms = None
                ime._last_press_ms = None
                ime._last_key = None
                ime._last_release_ms = None
            except Exception:
                pass

    cap.release()
cv2.destroyAllWindows()
