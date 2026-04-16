import taichi as ti
import numpy as np

ti.init(arch=ti.gpu)

# =========================
# 基本参数
# =========================
WIDTH = 800
HEIGHT = 800
NUM_SEGMENTS = 300              # 每一段曲线的采样数
MAX_CONTROL_POINTS = 100        # 最大控制点数量

CURVE_COLOR = ti.Vector([0.0, 1.0, 0.0])   # 绿色曲线
BG_COLOR = ti.Vector([0.0, 0.0, 0.0])      # 黑色背景

# 最多支持的曲线点数量：
# 最多约有 (MAX_CONTROL_POINTS - 1) / 3 段，每段 NUM_SEGMENTS+1 个点
MAX_CURVE_POINTS = (MAX_CONTROL_POINTS // 3 + 1) * (NUM_SEGMENTS + 1)

# =========================
# GPU 字段
# =========================
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(WIDTH, HEIGHT))
curve_points_field = ti.Vector.field(2, dtype=ti.f32, shape=MAX_CURVE_POINTS)

# 分开给 circles 和 lines 用，避免数据冲突
gui_points_circles = ti.Vector.field(2, dtype=ti.f32, shape=MAX_CONTROL_POINTS)
gui_points_lines = ti.Vector.field(2, dtype=ti.f32, shape=MAX_CONTROL_POINTS)

# Python 端控制点
control_points = []


# =========================
# Kernel
# =========================
@ti.kernel
def clear_pixels():
    for i, j in pixels:
        pixels[i, j] = BG_COLOR


@ti.kernel
def draw_curve_kernel(n: ti.i32):
    for i in range(n):
        p = curve_points_field[i]
        x = int(p[0] * (WIDTH - 1))
        y = int(p[1] * (HEIGHT - 1))

        if 0 <= x < WIDTH and 0 <= y < HEIGHT:
            # 画粗一点，更明显
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    nx = x + dx
                    ny = y + dy
                    if 0 <= nx < WIDTH and 0 <= ny < HEIGHT:
                        pixels[nx, ny] = CURVE_COLOR


# =========================
# 数学部分：De Casteljau
# =========================
def de_casteljau(points, t):
    temp = [np.array(p, dtype=np.float32) for p in points]

    while len(temp) > 1:
        next_level = []
        for i in range(len(temp) - 1):
            p = (1 - t) * temp[i] + t * temp[i + 1]
            next_level.append(p)
        temp = next_level

    return temp[0]


def compute_single_bezier(points):
    """
    计算一段贝塞尔曲线
    points 可以是 2/3/4 个点
    """
    curve = np.zeros((NUM_SEGMENTS + 1, 2), dtype=np.float32)
    for i in range(NUM_SEGMENTS + 1):
        t = i / NUM_SEGMENTS
        curve[i] = de_casteljau(points, t)
    return curve


def compute_bezier_segments(points):
    """
    不限制总点数：
    - 2个点：画直线
    - 3个点：画二次贝塞尔
    - 4个及以上：采用分段三次贝塞尔
      分段方式：
      P0 P1 P2 P3 -> 第一段
      P3 P4 P5 P6 -> 第二段
      P6 P7 P8 P9 -> 第三段
      ...
    """
    n = len(points)

    if n < 2:
        return None

    # 2个点：直线
    if n == 2:
        return compute_single_bezier(points[:2])

    # 3个点：二次贝塞尔
    if n == 3:
        return compute_single_bezier(points[:3])

    # 4个及以上：分段三次贝塞尔
    segments = []
    i = 0
    while i + 3 < n:
        seg_points = points[i:i + 4]
        curve = compute_single_bezier(seg_points)
        segments.append(curve)
        i += 3

    # 如果最后剩下 2 或 3 个点，也补一小段，避免尾部点白点了不参与曲线
    remain = n - i
    if remain == 2:
        tail_curve = compute_single_bezier(points[i:i + 2])
        segments.append(tail_curve)
    elif remain == 3:
        tail_curve = compute_single_bezier(points[i:i + 3])
        segments.append(tail_curve)

    if len(segments) == 0:
        return None

    # 拼接时去掉后续每段的第一个点，避免段与段连接处重复
    result = [segments[0]]
    for seg in segments[1:]:
        result.append(seg[1:])

    return np.concatenate(result, axis=0)


# =========================
# GUI 辅助
# =========================
def update_circle_points(points):
    """
    圆点：没用到的位置丢到屏幕外
    """
    arr = np.full((MAX_CONTROL_POINTS, 2), -10.0, dtype=np.float32)
    for i, p in enumerate(points):
        arr[i] = p
    gui_points_circles.from_numpy(arr)


def update_line_points(points):
    """
    折线：未使用位置重复最后一个真实点
    避免 lines() 连接到 (-10, -10) 产生长斜线
    """
    arr = np.zeros((MAX_CONTROL_POINTS, 2), dtype=np.float32)

    if len(points) == 0:
        arr[:] = [-10.0, -10.0]
    else:
        for i in range(len(points)):
            arr[i] = points[i]
        for i in range(len(points), MAX_CONTROL_POINTS):
            arr[i] = points[-1]

    gui_points_lines.from_numpy(arr)


def is_too_close(new_point, points, threshold=0.012):
    """
    防止在同一位置重复点太近
    """
    px, py = new_point
    for x, y in points:
        if (px - x) ** 2 + (py - y) ** 2 < threshold ** 2:
            return True
    return False


# =========================
# 主循环
# =========================
window = ti.ui.Window("Bezier Curve", (WIDTH, HEIGHT))
canvas = window.get_canvas()

while window.running:
    clear_pixels()

    if window.get_event(ti.ui.PRESS):
        if window.event.key == ti.ui.LMB:
            if len(control_points) < MAX_CONTROL_POINTS:
                pos = window.get_cursor_pos()
                point = [pos[0], pos[1]]

                if not is_too_close(point, control_points):
                    control_points.append(point)

        elif window.event.key == 'c':
            control_points.clear()

    # 计算并绘制曲线
    if len(control_points) >= 2:
        curve_np = compute_bezier_segments(control_points)
        if curve_np is not None:
            count = min(len(curve_np), MAX_CURVE_POINTS)
            curve_points_field.from_numpy(
                np.pad(
                    curve_np[:count],
                    ((0, MAX_CURVE_POINTS - count), (0, 0)),
                    mode='constant'
                ).astype(np.float32)
            )
            draw_curve_kernel(count)

    # 先显示绿色曲线
    canvas.set_image(pixels)

    # 再画红点
    if len(control_points) > 0:
        update_circle_points(control_points)
        canvas.circles(gui_points_circles, radius=0.008, color=(1, 0, 0))

    # 再画灰色控制多边形
    if len(control_points) >= 2:
        update_line_points(control_points)
        canvas.lines(gui_points_lines, width=0.002, color=(0.7, 0.7, 0.7))

        # 最后再补画一次控制点，防止被线盖住
        update_circle_points(control_points)
        canvas.circles(gui_points_circles, radius=0.008, color=(1, 0, 0))

    window.show()