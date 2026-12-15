"""Deterministic synthetic macOS-style desktop UI screenshot generator.

Produces a crisp, zero-PII 16:10 UI image with realistic visual density
(menu bar, sidebar, toolbar icons, form fields, buttons, and table rows) so
vision encoder benchmarks reflect realistic desktop frequency content.
"""

from __future__ import annotations

from PIL import Image, ImageDraw


def generate_macos_ui_screenshot(width: int, height: int) -> Image.Image:
    """Render a deterministic synthetic macOS desktop window at (width, height)."""
    if width < 64 or height < 64:
        raise ValueError(f"Resolution too small for UI screenshot: {width}x{height}")

    img = Image.new("RGB", (width, height), color=(28, 32, 42))
    draw = ImageDraw.Draw(img)

    # Top macOS menu bar
    menubar_h = max(16, int(height * 0.032))
    draw.rectangle([0, 0, width, menubar_h], fill=(20, 22, 28))
    for i in range(6):
        x0 = int(width * (0.02 + i * 0.065))
        x1 = x0 + max(18, int(width * 0.042))
        y0 = max(3, int(menubar_h * 0.28))
        y1 = max(y0 + 3, int(menubar_h * 0.72))
        draw.rounded_rectangle([x0, y0, x1, y1], radius=3, fill=(140, 148, 165))

    # Main app window container
    pad_x = max(12, int(width * 0.03))
    pad_top = menubar_h + max(10, int(height * 0.025))
    pad_bottom = max(16, int(height * 0.06))
    win_x0, win_y0 = pad_x, pad_top
    win_x1, win_y1 = width - pad_x, height - pad_bottom
    draw.rounded_rectangle(
        [win_x0, win_y0, win_x1, win_y1],
        radius=10,
        fill=(245, 247, 250),
        outline=(90, 98, 112),
        width=1,
    )

    # Window title bar + traffic lights
    title_h = max(22, int((win_y1 - win_y0) * 0.065))
    draw.rectangle([win_x0 + 1, win_y0 + 1, win_x1 - 1, win_y0 + title_h], fill=(230, 234, 240))
    dot_r = max(3, int(title_h * 0.18))
    dot_cy = win_y0 + title_h // 2
    for idx, color in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        cx = win_x0 + 14 + idx * (dot_r * 3)
        draw.ellipse([cx - dot_r, dot_cy - dot_r, cx + dot_r, dot_cy + dot_r], fill=color)

    # Toolbar search pill + action buttons
    search_x0 = win_x0 + int((win_x1 - win_x0) * 0.28)
    search_x1 = win_x0 + int((win_x1 - win_x0) * 0.68)
    draw.rounded_rectangle(
        [search_x0, win_y0 + 5, search_x1, win_y0 + title_h - 5],
        radius=6,
        fill=(255, 255, 255),
        outline=(195, 200, 210),
    )
    btn_x1 = win_x1 - 12
    btn_x0 = btn_x1 - max(48, int((win_x1 - win_x0) * 0.09))
    draw.rounded_rectangle(
        [btn_x0, win_y0 + 5, btn_x1, win_y0 + title_h - 5],
        radius=5,
        fill=(45, 114, 210),
    )

    # Left sidebar (Slack/Finder style)
    sidebar_w = int((win_x1 - win_x0) * 0.22)
    sb_x1 = win_x0 + sidebar_w
    draw.rectangle([win_x0 + 1, win_y0 + title_h, sb_x1, win_y1 - 1], fill=(236, 239, 244))
    draw.line([sb_x1, win_y0 + title_h, sb_x1, win_y1], fill=(210, 214, 222), width=1)

    item_h = max(16, int((win_y1 - win_y0 - title_h) / 14))
    for i in range(11):
        iy = win_y0 + title_h + 10 + i * item_h
        if iy + item_h > win_y1 - 8:
            break
        bg = (45, 114, 210) if i == 3 else (222, 226, 234)
        draw.rounded_rectangle(
            [win_x0 + 10, iy, sb_x1 - 10, iy + item_h - 5],
            radius=4,
            fill=bg,
        )

    # Main content area: dense table/form rows + icon buttons
    content_x0 = sb_x1 + 16
    content_x1 = win_x1 - 16
    content_y0 = win_y0 + title_h + 14

    # Header KPI cards
    card_h = max(32, int((win_y1 - content_y0) * 0.14))
    card_gap = 10
    card_w = (content_x1 - content_x0 - 2 * card_gap) // 3
    for c in range(3):
        cx0 = content_x0 + c * (card_w + card_gap)
        draw.rounded_rectangle(
            [cx0, content_y0, cx0 + card_w, content_y0 + card_h],
            radius=6,
            fill=(255, 255, 255),
            outline=(215, 220, 228),
        )
        draw.rectangle(
            [cx0 + 10, content_y0 + 10, cx0 + int(card_w * 0.55), content_y0 + 16],
            fill=(150, 158, 172),
        )
        draw.rectangle(
            [cx0 + 10, content_y0 + 22, cx0 + int(card_w * 0.78), content_y0 + card_h - 10],
            fill=(50, 58, 72),
        )

    # Dense grid / spreadsheet-like rows with action buttons
    table_y0 = content_y0 + card_h + 16
    row_h = max(18, int((win_y1 - table_y0 - 16) / 10))
    for r in range(10):
        ry0 = table_y0 + r * row_h
        if ry0 + row_h > win_y1 - 10:
            break
        row_bg = (255, 255, 255) if r % 2 == 0 else (248, 250, 253)
        draw.rectangle(
            [content_x0, ry0, content_x1, ry0 + row_h - 2],
            fill=row_bg,
            outline=(225, 229, 236),
        )
        # Checkbox
        cb_size = max(8, min(14, row_h - 8))
        cb_y = ry0 + (row_h - cb_size) // 2
        draw.rectangle(
            [content_x0 + 8, cb_y, content_x0 + 8 + cb_size, cb_y + cb_size],
            outline=(130, 138, 152),
            fill=(45, 114, 210) if r in (1, 4) else (255, 255, 255),
        )
        # Simulated text columns
        for col, frac in enumerate([0.08, 0.34, 0.58, 0.76]):
            tx0 = content_x0 + int((content_x1 - content_x0) * frac)
            tw = int((content_x1 - content_x0) * (0.14 if col < 3 else 0.09))
            draw.rectangle(
                [tx0, ry0 + row_h // 3, tx0 + tw, ry0 + (2 * row_h) // 3],
                fill=(75, 84, 99) if col == 0 else (140, 148, 162),
            )
        # Small right-aligned action pill ("Export" / "Edit" target)
        ax1 = content_x1 - 8
        ax0 = ax1 - max(28, int((content_x1 - content_x0) * 0.08))
        draw.rounded_rectangle(
            [ax0, ry0 + 3, ax1, ry0 + row_h - 5],
            radius=3,
            fill=(232, 240, 254),
            outline=(160, 190, 240),
        )

    # Bottom macOS Dock strip
    dock_w = int(width * 0.42)
    dock_x0 = (width - dock_w) // 2
    dock_y0 = height - max(14, int(height * 0.045))
    draw.rounded_rectangle(
        [dock_x0, dock_y0, dock_x0 + dock_w, height - 3],
        radius=8,
        fill=(55, 62, 76),
        outline=(95, 104, 120),
    )

    return img
