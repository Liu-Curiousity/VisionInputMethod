import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Unicode text rendering helper (fixes Chinese showing as ??? in OpenCV)
try:
    from cjk_text import get_text_size as _cjk_get_text_size
    from cjk_text import put_text_unicode as _cjk_put_text
except Exception:  # pragma: no cover
    _cjk_get_text_size = None
    _cjk_put_text = None

# ===== Pinyin Input Method (3x3 trinary + control key) config =====
# 触摸到哪个指尖 -> 哪个数字（食指/中指/无名指/小指）
FINGERTIP_TO_DIGIT = {
    8: 0,
    12: 1,
    16: 2,
    20: 3,  # control
}

# 0/1/2 三进制三位码 => 27 个 token：a-z + SPECIAL
TRINARY_CODE_LEN = 3

# 时间参数
IME_DEBOUNCE_MS = 180
IME_RELEASE_GAP_MS = 80

# control key timing
CTRL_LONG_PRESS_MS = 520  # hold for backspace
CTRL_DOUBLE_TAP_MS = 320  # two short presses within this count as double

# 候选分页：每页 3 个，正好用 0/1/2 直选
CANDIDATES_PER_PAGE = 3


def _trits_to_value(trits):
    if len(trits) != TRINARY_CODE_LEN:
        return None
    return int(trits[0]) * 9 + int(trits[1]) * 3 + int(trits[2])


def _trits_to_token(trits):
    """Map 000..221 => a..z, 222 => SPECIAL."""
    v = _trits_to_value(trits)
    if v is None:
        return None
    if 0 <= v < 26:
        return chr(ord('a') + v)
    if v == 26:
        return "<SPECIAL>"  # 222
    return None


def _safe_import_pypinyin():
    try:
        from pypinyin import pinyin, Style  # type: ignore

        return pinyin, Style
    except Exception:
        return None, None


_PYPINYIN_PINYIN, _PYPINYIN_STYLE = _safe_import_pypinyin()


def default_candidate_lookup(pinyin_str: str):
    """A tiny offline candidate provider.

    Priority:
      1) If pypinyin is available, we generate candidate hanzi by matching common single-char
         readings for each syllable and combining (best-effort).
      2) Fallback to echo the pinyin string.

    Note: This is intentionally lightweight. You can plug in a better dictionary later.
    """
    pinyin_str = (pinyin_str or "").strip().lower()
    if not pinyin_str:
        return []

    # Very small built-in mapping for common syllables -> frequent chars.
    # This makes the IME usable even without an external dict.
    builtin = {
        "ni": ["你", "尼", "呢"],
        "hao": ["好", "号", "浩"],
        "ma": ["吗", "妈", "马"],
        "wo": ["我", "握", "窝"],
        "shi": ["是", "时", "市"],
        "de": ["的", "得", "德"],
        "bu": ["不", "步", "布"],
        "le": ["了", "乐", "勒"],
        "ai": ["爱", "矮", "哀"],
        "zhong": ["中", "种", "终"],
        "guo": ["国", "过", "果"],
    }

    # If it's a single syllable and we know it, return quick candidates.
    if pinyin_str in builtin:
        return builtin[pinyin_str] + [pinyin_str]

    # If pypinyin exists, try to convert to hanzi by treating the input as pinyin and
    # returning a few best-effort combos for 1-2 syllables.
    # pypinyin itself doesn't provide pinyin->hanzi, so we only do a tiny heuristic:
    # split by apostrophe or space, and map each syllable through builtin table.
    syllables = []
    for part in pinyin_str.replace("'", " ").split():
        if part:
            syllables.append(part)

    if syllables and all(s in builtin for s in syllables):
        # Combine first candidates for each syllable to make 1-3 short phrases.
        combos = []
        for k in range(3):
            phrase = "".join(builtin[s][k % len(builtin[s])] for s in syllables)
            combos.append(phrase)
        # De-dup while keeping order
        out = []
        for c in combos:
            if c not in out:
                out.append(c)
        out.append(pinyin_str)
        return out

    # Fallback: show pinyin itself as candidate, so user can at least commit.
    return [pinyin_str]


class TrinaryPinyinIME:
    """0/1/2 encode letters via 3-trit codes; 3 is a control key.

    Input contract:
      - update(touched_joint_idx, now_ms) is fed by gesture layer.
      - It internally detects key press/release + control key short/double/long.

    Behavior:
      - Letters: every 3 trits decode into a-z; appended to pinyin_buffer.
      - SPECIAL(222): refresh candidates (acts as syllable separator / candidate trigger).
      - Control key (digit 3):
          * short press: commit current candidate (or pinyin as-is)
          * double tap: next candidates page
          * long press: backspace (buffer first, else committed text)
      - In candidates state, digit 0/1/2 on a new press selects candidate 1/2/3.
    """

    def __init__(
        self,
        *,
        debounce_ms=IME_DEBOUNCE_MS,
        release_gap_ms=IME_RELEASE_GAP_MS,
        ctrl_long_press_ms=CTRL_LONG_PRESS_MS,
        ctrl_double_tap_ms=CTRL_DOUBLE_TAP_MS,
        fingertip_to_digit=None,
        candidate_lookup=None,
    ):
        self.debounce_ms = int(debounce_ms)
        self.release_gap_ms = int(release_gap_ms)
        self.ctrl_long_press_ms = int(ctrl_long_press_ms)
        self.ctrl_double_tap_ms = int(ctrl_double_tap_ms)
        self.fingertip_to_digit = dict(fingertip_to_digit or FINGERTIP_TO_DIGIT)

        self.lookup_candidates = candidate_lookup or default_candidate_lookup

        self.text = ""  # committed output
        self.pinyin_buffer = ""
        self._pending_trits = []  # current unfinished 0/1/2 sequence

        self.candidates = []
        self.page_index = 0

        # gesture-level debouncing
        self._last_press_ms = None
        self._last_key = None
        self._last_release_ms = None

        # control key tracking
        self._ctrl_pressed_since = None
        self._ctrl_last_short_ms = None
        self._ctrl_long_fired = False

        self.last_event = ""

        # When True, digit 0/1/2 presses will select candidate 1/2/3.
        # When False (default), digit 0/1/2 always extend the trit code to produce letters.
        self.selection_mode = False

    @property
    def pending_code(self):
        return "".join(str(d) for d in self._pending_trits)

    def _refresh_candidates(self):
        self.candidates = self.lookup_candidates(self.pinyin_buffer)
        self.page_index = 0
        # keep selection_mode as-is; opening selection should be explicit

    def _commit_text(self, s: str):
        if not s:
            return
        self.text += s

    def _commit_current(self):
        # If we have candidates, commit current page's first item (highlighted).
        if self.candidates:
            idx = self.page_index * CANDIDATES_PER_PAGE
            if 0 <= idx < len(self.candidates):
                self._commit_text(self.candidates[idx])
                self.last_event = f"COMMIT:{self.candidates[idx]}"
            else:
                self._commit_text(self.pinyin_buffer)
                self.last_event = f"COMMIT_RAW:{self.pinyin_buffer}"
        else:
            self._commit_text(self.pinyin_buffer)
            if self.pinyin_buffer:
                self.last_event = f"COMMIT_RAW:{self.pinyin_buffer}"

        self.pinyin_buffer = ""
        self._pending_trits = []
        self.candidates = []
        self.page_index = 0
        self.selection_mode = False

    def _backspace(self):
        if self._pending_trits:
            self._pending_trits = self._pending_trits[:-1]
            self.last_event = "BS:pending"
            return
        if self.pinyin_buffer:
            self.pinyin_buffer = self.pinyin_buffer[:-1]
            self.last_event = "BS:pinyin"
            self._refresh_candidates() if self.pinyin_buffer else None
            if not self.pinyin_buffer:
                self.selection_mode = False
            return
        if self.text:
            self.text = self.text[:-1]
            self.last_event = "BS:text"

    def _page_next(self):
        if not self.candidates:
            self._refresh_candidates()
        if not self.candidates:
            return
        pages = max(1, (len(self.candidates) + CANDIDATES_PER_PAGE - 1) // CANDIDATES_PER_PAGE)
        self.page_index = (self.page_index + 1) % pages
        self.last_event = f"PAGE:{self.page_index + 1}/{pages}"

    def _select_candidate(self, local_index_0_based: int):
        if not self.candidates:
            self._refresh_candidates()
        if not self.candidates:
            return
        idx = self.page_index * CANDIDATES_PER_PAGE + local_index_0_based
        if 0 <= idx < len(self.candidates):
            self._commit_text(self.candidates[idx])
            self.last_event = f"SELECT:{local_index_0_based + 1}:{self.candidates[idx]}"
            self.pinyin_buffer = ""
            self._pending_trits = []
            self.candidates = []
            self.page_index = 0
            self.selection_mode = False

    def _on_letter_token(self, token: str):
        if token == "<SPECIAL>":
            self._refresh_candidates()
            self.last_event = "SPECIAL:refresh"
            return

        if len(token) == 1 and 'a' <= token <= 'z':
            self.pinyin_buffer += token
            self.last_event = f"LETTER:{token}"
            # auto refresh candidates as you type (optional but useful)
            self._refresh_candidates()

    def _record_trit_and_maybe_decode(self, digit012: int):
        self._pending_trits.append(int(digit012))
        if len(self._pending_trits) == TRINARY_CODE_LEN:
            token = _trits_to_token(self._pending_trits)
            self._pending_trits = []
            if token:
                self._on_letter_token(token)
            else:
                self.last_event = "DECODE:invalid"

    def _gesture_press_allowed(self, now_ms: int):
        if self._last_release_ms is not None and (now_ms - self._last_release_ms) < self.release_gap_ms:
            return False
        if self._last_press_ms is not None and (now_ms - self._last_press_ms) < self.debounce_ms:
            return False
        return True

    def _handle_control_release(self, now_ms: int):
        # long press already fired: don't also treat as short.
        if self._ctrl_pressed_since is None:
            return
        self._ctrl_pressed_since = None

        if self._ctrl_long_fired:
            self._ctrl_long_fired = False
            return

        # short press; check double tap
        if self._ctrl_last_short_ms is not None and (now_ms - self._ctrl_last_short_ms) <= self.ctrl_double_tap_ms:
            self._ctrl_last_short_ms = None
            self._page_next()
            # if we are paging, we are in an explicit candidate navigation context
            if self.candidates:
                self.selection_mode = True
            return

        self._ctrl_last_short_ms = now_ms

        # If we already opened selection, short press commits the highlighted candidate.
        # Otherwise, short press opens selection (if candidates exist), or commits raw pinyin.
        if self.selection_mode and self.candidates:
            self._commit_current()
            return

        if not self.candidates and self.pinyin_buffer:
            self._refresh_candidates()

        if self.candidates:
            self.selection_mode = True
            self.last_event = "CTRL:open_select"
            return

        self._commit_current()

    def update(self, touched_joint_idx, now_ms):
        """Update with current touched joint (or None). Returns view-model events."""
        # handle control long-press while held
        if self._ctrl_pressed_since is not None and not self._ctrl_long_fired:
            if (now_ms - self._ctrl_pressed_since) >= self.ctrl_long_press_ms:
                self._ctrl_long_fired = True
                self._backspace()

        # release path
        if touched_joint_idx is None:
            if self._last_key is not None:
                # if last key was control, process release
                if self._last_key == 20:
                    self._handle_control_release(now_ms)
            self._last_key = None
            self._last_release_ms = now_ms
            return

        digit = self.fingertip_to_digit.get(int(touched_joint_idx))
        if digit is None:
            return

        key = int(touched_joint_idx)
        if self._last_key == key:
            return

        if not self._gesture_press_allowed(now_ms):
            return

        self._last_press_ms = now_ms
        self._last_key = key

        # control key press
        if digit == 3:
            self._ctrl_pressed_since = now_ms
            self._ctrl_long_fired = False
            self.last_event = "CTRL:press"
            return

        # Candidate selection ONLY when explicitly opened.
        if self.selection_mode and self.candidates:
            self._select_candidate(int(digit))
            return

        # composing: record trit
        self._record_trit_and_maybe_decode(int(digit))


def overlay_ime_status(image, ime: TrinaryPinyinIME):
    """在左上角显示输入法状态（已上屏文本 + 拼音缓冲 + 候选）。"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.1
    thickness = 2

    # candidates current page
    cand_line = "Candidates: (none)"
    if ime.candidates:
        start = ime.page_index * CANDIDATES_PER_PAGE
        page = ime.candidates[start : start + CANDIDATES_PER_PAGE]
        parts = []
        for i, c in enumerate(page, start=1):
            parts.append(f"{i}.{c}")
        pages = max(1, (len(ime.candidates) + CANDIDATES_PER_PAGE - 1) // CANDIDATES_PER_PAGE)
        cand_line = f"Candidates({ime.page_index + 1}/{pages}): " + " ".join(parts)

    legend = "0/1/2=trits | 222=SPECIAL(refresh) | 3=open/select  3x2=page  3 hold=BS"

    lines = [
        f"Text: {ime.text}",
        f"Pinyin: {ime.pinyin_buffer}",
        f"Pending trits: {ime.pending_code}",
        cand_line,
        f"SelectMode: {ime.selection_mode}",
        f"Last: {ime.last_event}",
        legend,
    ]

    x, y = 10, 40
    for line in lines:
        # Use PIL measurement when available (for CJK), else fallback to OpenCV.
        if _cjk_get_text_size is not None:
            text_w, text_h = _cjk_get_text_size(line, font_size=28)
            baseline = 8
        else:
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

        if _cjk_put_text is not None:
            # Pillow uses top-left origin; adjust y to match the previous OpenCV baseline usage.
            _cjk_put_text(image, line, (x, y - text_h), font_size=28, color=(255, 255, 255))
        else:
            cv2.putText(image, line, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

        y += int(32 * (font_scale / 1.1)) + 10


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

    if _cjk_get_text_size is not None:
        text_w, text_h = _cjk_get_text_size(text, font_size=36)
        baseline = 8
    else:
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
    if _cjk_put_text is not None:
        _cjk_put_text(image, text, (x, y - text_h), font_size=36, color=(255, 255, 255))
    else:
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


if __name__ == "__main__":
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
        ime = TrinaryPinyinIME()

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

            # 在左上角显示输入法状态（已上屏文本 + 拼音缓冲 + 候选）
            overlay_ime_status(image, ime)

            # 绘制结果（只用 OpenCV 的 circle/line；骨架连接自行实现）
            draw_hand_landmarks(image, result.hand_landmarks)

            cv2.imshow('MediaPipe Hands', image)
            # 读取键盘按键：支持 ESC 退出，按 'c' 或 'C' 清除已输入文本并重置 pending 状态
            key = cv2.waitKey(5) & 0xFF
            if key == 27:  # ESC
                break
            elif key == ord('c') or key == ord('C'):
                # 清除已上屏文本与拼音缓冲，并重置状态机内部计时，避免残留影响
                try:
                    ime.text = ""
                    ime.pinyin_buffer = ""
                    ime._pending_trits = []
                    ime.candidates = []
                    ime.page_index = 0
                    ime._last_press_ms = None
                    ime._last_key = None
                    ime._last_release_ms = None
                    ime._ctrl_pressed_since = None
                    ime._ctrl_last_short_ms = None
                    ime._ctrl_long_fired = False
                    ime.last_event = ""
                except Exception:
                    pass

        cap.release()
    cv2.destroyAllWindows()
