"""Phase 4 / Lesson 01 — 为什么灰度是加权和，不是平均？"""
import numpy as np

# 纯色: 每个通道只有一种原色打满, 其余为 0
pure = {
    "纯红 (255,0,0)": (255, 0, 0),
    "纯绿 (0,255,0)": (0, 255, 0),
    "纯蓝 (0,0,255)": (0, 0, 255),
}
BT601 = np.array([0.299, 0.587, 0.114])
BT709 = np.array([0.2126, 0.7152, 0.0722])

print(f"{'颜色':>16} | {'平均':>6} | {'BT.601':>7} | {'BT.709':>7} | 601/平均")
print("-" * 62)
for name, rgb in pure.items():
    v = np.array(rgb, dtype=np.float32)
    mean = float(v.mean())
    y601 = float(v @ BT601)
    y709 = float(v @ BT709)
    print(f"{name:>16} | {mean:6.1f} | {y601:7.1f} | {y709:7.1f} | {y601/mean:6.2f}x")

print("\n权重和:", BT601.sum(), "/", BT709.sum(), "  <- 都必须等于 1.0, 否则整图亮度会漂移")

# 两个标准从同一个 RGB 出发给出不同答案: 说明它编码的是"人怎么看", 不是"传感器怎么采"
print("\n同一张图, 两套标准:")
rng = np.random.default_rng(0)
img = rng.integers(0, 256, (4, 4, 3)).astype(np.float32)
g601, g709 = img @ BT601, img @ BT709
print(f"BT.601 vs BT.709 灰度最大差: {np.abs(g601 - g709).max():.2f} / 255")
print("若权重来自传感器, 换标准不可能改变结果 -> 所以它来自人眼模型")

# 等权平均为什么错: 把一张真彩图变灰
rgb = np.stack([
    np.full((64, 64), 200),   # R
    np.full((64, 64), 220),   # G 偏绿
    np.full((64, 64), 60),    # B
], axis=-1).astype(np.float32)
y = rgb @ BT601
print(f"\n偏绿图像: 平均法={rgb.mean():.1f}  601加权={y.mean():.1f}  "
      f"-> 平均法把它算亮了 {rgb.mean()-y.mean():.1f} 级")
