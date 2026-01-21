import os

import cv2
import numpy as np

from cjk_text import find_cjk_font_path, put_text_unicode


def main():
    img = np.zeros((240, 640, 3), dtype=np.uint8)

    font_path = find_cjk_font_path()
    if not font_path:
        raise RuntimeError(
            "No CJK font found. Set env var CJK_FONT_PATH to a .ttf/.ttc file (e.g. C:\\Windows\\Fonts\\msyh.ttc)."
        )

    put_text_unicode(img, "中文测试：你好，世界", (10, 20), font_size=40, color=(255, 255, 255))
    put_text_unicode(img, "Candidates: 1.你 2.好 3.吗", (10, 80), font_size=32, color=(0, 255, 255))

    out_path = os.path.join(os.path.dirname(__file__), "cjk_render_out.png")
    cv2.imwrite(out_path, img)
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()

