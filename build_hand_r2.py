"""构建第二轮手背数据集（可按第 4 通道的不同做法生成多个变体）。

三个已标注 session（s1 75 帧 / s3 101 帧 / s5 89 帧，共 265 帧）合成一套干净数据集，
按「训两人、验两人、测第三人」划分：

    train  s1 + s3 里去掉验证帧后剩下的
    val    从 s1 + s3 按固定间隔抽 30 帧
    test   s5 全部 89 帧（跨人，答辩用）

第 4 通道的编码固定不变（与第一轮基准逐位一致）：
    ch4 = 1 + (clip(d, 1100, 1850) - 1100) * 254 / 750，**截断取整**
    d == 0 或 65535 -> ch4 = 0

--depth 决定洞的位置怎么处理，其余像素一个都不动：

    raw       一个像素都不补，洞留 0（这是基准 D0）
    filtered  用 out_npy_filtered（上游 filter_depth.py 滤波后的整张图）
    median    洞里填这一帧有效像素的中位数
    inpaint   洞里填 OpenCV inpaint(Telea)，半径 3，与第一轮同参数
    zero      洞里填 0，等同于 raw，只为对照留名
    gen       整张图都用 26 生成的相对深度，真实深度一个像素不用（C6）
    fuse      洞以外用真实深度，洞里用对齐到同一尺度的生成深度（C5，取长补短）

s3 的关键点编号与 s1 不一致（K0↔K1、K3↔K4 对调），入库前统一成 s1 体系。

用法：
    python build_hand_r2.py --depth raw            # 建基准
    python build_hand_r2.py --depth raw --check    # 只统计不写文件
    python build_hand_r2.py --depth median --out-name hand_r2_median
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

import paths

sys.stdout.reconfigure(encoding="utf-8")

RAW = Path(r"H:\YJJ\Yolo_RGBD\Resource\hand_back\raw")
DS_ROOT = Path(r"H:\YJJ\Yolo_RGBD\Resource\hand_back\datasets")

CLASS_NAME = "hand"                                                    # 数据集只有一个类别：手掌
KPT = 7                                                                # 每只手 7 个关键点
DEPTH_LOW = 1100.0                                                     # 深度有效下限（毫米）
DEPTH_HIGH = 1850.0                                                    # 深度有效上限（毫米）
VAL_COUNT = 30                                                         # 验证集帧数
VAL_EVERY = 6                                                          # 从合并序列里每隔几帧抽一帧做验证

# 每个 session 在入库前要做的关键点重排；None 表示原顺序就是 s1 体系
PERM = {
    "session1_200146": None,                                           # s1 本身就是基准体系
    "session3_200348": [1, 0, 2, 4, 3, 5, 6],                          # s3：K0↔K1、K3↔K4
    "session5_200946": None,                                           # s5 已验证与 s1 一致
}
TEST_SESSION = "session5_200946"                                       # 整段留作跨人测试集
TRAIN_SESSIONS = ["session1_200146", "session3_200348"]                # 另外两人进训练池


def list_labeled(session, depth_mode):
    """列出某 session 里「图、深度、标签」三样齐全的帧，按时间戳升序。"""
    base = RAW / session
    lab_dir = base / "image" / "labels"
    dep_dir = base / ("out_npy_filtered" if depth_mode == "filtered" else "npy")
    if not lab_dir.is_dir() or not dep_dir.is_dir():
        return []

    stems = []
    for path in sorted(lab_dir.glob("*.txt")):
        stem = path.stem
        img = base / "image" / (stem + ".jpg")
        ts = stem[len("color_"):] if stem.startswith("color_") else stem
        npy = dep_dir / ("depth_" + ts + ".npy")
        if img.is_file() and npy.is_file():
            stems.append(stem)
    return stems


def read_label(path, perm):
    """读一行 YOLO pose 标签，按需重排关键点，返回 (框, 关键点)。"""
    vals = np.loadtxt(path).reshape(-1)
    if vals.size != 5 + KPT * 3:
        raise ValueError(f"标签字段数异常（期望 {5 + KPT * 3}，实际 {vals.size}）: {path}")

    box = vals[1:5].astype(np.float64)                                  # cx cy w h
    kps = vals[5:].reshape(KPT, 3).astype(np.float64)                   # x y v
    if perm is not None:
        kps = kps[perm]
    return box, kps


def format_label(box, kps):
    """把框和关键点写回一行 YOLO pose 标签文本。"""
    pieces = ["0"] + [f"{v:.6f}" for v in box]
    for i in range(KPT):
        pieces += [f"{kps[i, 0]:.6f}", f"{kps[i, 1]:.6f}", str(int(kps[i, 2]))]
    return " ".join(pieces) + "\n"


def load_depth_mm(npy_path, mode):
    """读一张深度图并返回毫米值（洞已按 mode 处理过）。"""
    d = np.load(str(npy_path))
    if d.ndim == 3:
        d = d[..., 0]
    d = d.astype(np.float64)

    if mode == "filtered":
        return d                                                       # 上游已填平，直接用

    invalid = (d == 0) | (d == 65535)
    if not invalid.any():
        return d

    if mode in ("raw", "zero"):
        filled = d.copy()
        filled[invalid] = 0.0                                          # 洞留 0，编码时会变成 ch4=0
        return filled

    valid = ~invalid
    if not valid.any():
        return np.zeros_like(d)

    if mode == "median":
        filled = d.copy()
        filled[invalid] = float(np.median(d[valid]))                   # 用这一帧的中位距离顶掉洞
        return filled

    if mode == "inpaint":
        # inpaint 要求 float32 单通道，且先把洞置 0
        src = d.astype(np.float32).copy()
        src[invalid] = 0.0
        mask = invalid.astype(np.uint8) * 255
        fixed = cv2.inpaint(src, mask, 3, cv2.INPAINT_TELEA)
        fixed[is_valid_mask(invalid)] = d[valid]                       # 洞以外的像素原样还回去
        return fixed.astype(np.float64)

    raise ValueError(f"未知的 depth 模式: {mode}")


def is_valid_mask(invalid):
    """返回「非洞」的布尔掩码，给 inpaint 之后还原有效区用。"""
    return ~invalid


def encode_depth(npy_path, mode, low, high):
    """把毫米深度编码成 0~255 的第 4 通道。"""
    d = load_depth_mm(npy_path, mode)
    return encode_mm(d, low, high)


def encode_mm(d, low, high):
    """毫米深度 → 0~255；无效像素（0 / 65535）留 0，其余按区间线性映射。"""
    invalid = (d == 0) | (d == 65535)
    clipped = np.clip(d, low, high)
    ch4 = np.zeros(d.shape, dtype=np.float64)
    ch4[~invalid] = 1.0 + (clipped[~invalid] - low) * 254.0 / (high - low)
    # 截断而不是四舍五入：第一轮数据集实测就是用截断生成的，这里必须对齐
    return np.clip(ch4, 0, 255).astype(np.uint8)


def gen_to_channel(generated, low_percentile, high_percentile):
    """生成出来的相对深度 → 1~255；按分位数裁剪，免得极值把中间段压扁。"""
    low_value = float(np.percentile(generated, low_percentile))
    high_value = float(np.percentile(generated, high_percentile))
    if high_value - low_value < 1e-6:
        return np.full(generated.shape, 128, dtype=np.uint8)
    normalized = (generated - low_value) / (high_value - low_value)
    return np.clip(np.round(1 + normalized * 254), 1, 255).astype(np.uint8)


def predict_gen_ch4(model, img_path, target_hw, low_percentile, high_percentile):
    """跑一次生成深度，返回与 RGB 同尺寸的 1~255 通道值（只有相对形状，没有米）。"""
    result = model.predict(str(img_path), verbose=False)[0]
    generated = np.asarray(result.depth.data.cpu()).squeeze().astype(np.float32)
    if generated.ndim != 2:
        raise RuntimeError(f"生成深度不是单通道 {generated.shape}: {img_path}")
    if generated.shape != target_hw:
        generated = cv2.resize(generated, (target_hw[1], target_hw[0]),
                               interpolation=cv2.INTER_LINEAR)
    return gen_to_channel(generated, low_percentile, high_percentile)


def fuse_ch4(npy_path, gen_ch4, low, high):
    """洞以外用真实深度的编码值，洞里换成对齐到同一尺度的生成值（取长补短）。

    对齐方式：在洞以外的像素上最小二乘拟合 a, b 使 (a·生成 + b) ≈ 真实编码值，
    这样生成值就被拉到跟真实值同一个尺度上，洞里填进去才不会比周围偏一大截。
    """
    d = load_depth_mm(npy_path, "raw")
    invalid = (d == 0) | (d == 65535)
    real_ch4 = encode_mm(d, low, high)
    stat = {"hole_pct": float(invalid.mean() * 100)}

    if not invalid.any():
        return real_ch4, {**stat, "fit_ok": True, "note": "这一帧没有洞"}

    valid = ~invalid
    if valid.sum() < 50:
        out = np.clip(gen_ch4.astype(np.float64), 1, 255).astype(np.uint8)
        return out, {**stat, "fit_ok": False, "note": "洞以外的像素太少，整张用生成值"}

    xs = gen_ch4[valid].astype(np.float64)
    ys = real_ch4[valid].astype(np.float64)
    if xs.std() < 1e-6:
        return real_ch4, {**stat, "fit_ok": False, "note": "生成深度没有起伏"}

    a, b = np.polyfit(xs, ys, 1)
    aligned = np.clip(np.rint(a * gen_ch4.astype(np.float64) + b), 1, 255)
    out = real_ch4.copy()
    out[invalid] = aligned[invalid].astype(np.uint8)
    return out, {**stat, "fit_ok": True, "a": float(a), "b": float(b),
                 "hole_saturated_pct": float((out[invalid] == 255).mean() * 100)}



def write_split(out_root, split, items, mode, low, high, model=None,
                low_pct=1.0, high_pct=99.0):
    """把一批帧写进 rgb/ 与 rgbd/ 两个目录，图片和标签同时落。"""
    for sub in ("rgb", "rgbd"):
        (out_root / sub / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / sub / "labels" / split).mkdir(parents=True, exist_ok=True)

    fuse_stats = []
    for item in items:
        stem = item["stem"]

        rgb = cv2.imread(str(item["img"]), cv2.IMREAD_UNCHANGED)
        if rgb is None:
            raise RuntimeError(f"读图失败: {item['img']}")
        if rgb.ndim == 2:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)
        bgr = rgb[:, :, :3].copy()

        if mode in ("gen", "fuse"):
            gen_ch4 = predict_gen_ch4(model, item["img"], bgr.shape[:2], low_pct, high_pct)
            if mode == "gen":
                ch4 = gen_ch4
            else:
                ch4, stat = fuse_ch4(item["npy"], gen_ch4, low, high)
                fuse_stats.append(stat)
        else:
            ch4 = encode_depth(item["npy"], mode, low, high)

        if ch4.shape != bgr.shape[:2]:
            raise RuntimeError(f"深度尺寸与 RGB 不一致: {item['npy']} {ch4.shape} vs {bgr.shape[:2]}")

        # 3 通道版存 jpg，4 通道版必须存 png（jpg 存不下第 4 层）
        cv2.imwrite(str(out_root / "rgb" / "images" / split / (stem + ".jpg")), bgr)
        cv2.imwrite(str(out_root / "rgbd" / "images" / split / (stem + ".png")),
                    np.dstack([bgr, ch4]))

        for sub in ("rgb", "rgbd"):
            (out_root / sub / "labels" / split / (stem + ".txt")).write_text(
                item["label_text"], encoding="utf-8", newline="\n")

    if fuse_stats:
        import statistics
        ok = [s for s in fuse_stats if s.get("fit_ok")]
        print(f"  {split} 融合统计：{len(fuse_stats)} 帧，拟合成功 {len(ok)} 帧，"
              f"洞区中位占比 {statistics.median([s['hole_pct'] for s in fuse_stats]):.2f}%，"
              f"洞区饱和中位 {statistics.median([s.get('hole_saturated_pct', 0) for s in ok]):.2f}%")



def build_yaml(out_root, path, channels, rgbd):
    """生成 ultralytics 训练用的 yaml。"""
    data_dir = out_root / ("rgbd" if rgbd else "rgb")
    lines = [
        f"path: {data_dir.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "nc: 1",
        f"names: {{0: {CLASS_NAME}}}",
    ]
    if rgbd:
        lines += ["rgbd: true"]
    lines += [f"channels: {channels}", f"kpt_shape: [{KPT}, 3]", ""]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


DEPTH_DESC = {
    "raw": "原生 npy 一个像素都不补，洞留 0（基准 D0）",
    "filtered": "out_npy_filtered，上游 filter_depth.py 滤波后的整张图（C1）",
    "median": "原生 npy，洞里填这一帧有效像素的中位数（C3）",
    "inpaint": "原生 npy，洞里填 cv2.inpaint(Telea) 半径 3（C4）",
    "zero": "原生 npy，洞里填 0，等同于 raw（C2，仅留名对照）",
    "gen": "整张图都用 26 生成的相对深度，真实深度一个像素不用（C6）",
    "fuse": "洞以外真实深度、洞里对齐后的生成深度（C5，取长补短）",
}

GEN_MODES = ("gen", "fuse")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", default="raw", choices=sorted(DEPTH_DESC),
                    help="第 4 通道洞里怎么处理，见 DEPTH_DESC")
    ap.add_argument("--out-name", default=None,
                    help="输出目录名，默认 hand_r2_<depth>；基准请显式传 hand_r2")
    ap.add_argument("--check", action="store_true", help="只统计不写文件")
    ap.add_argument("--low", type=float, default=DEPTH_LOW,
                    help=f"深度有效下限毫米，默认 {DEPTH_LOW}；缩窄区间调这个（D1）")
    ap.add_argument("--high", type=float, default=DEPTH_HIGH,
                    help=f"深度有效上限毫米，默认 {DEPTH_HIGH}；缩窄区间调这个（D1）")
    ap.add_argument("--depth-weights", default=str(paths.REPO / "yolo26n-depth.pt"),
                    help="生成深度的权重，只在 --depth gen/fuse 时用")
    ap.add_argument("--gen-low-percentile", type=float, default=1.0,
                    help="生成深度归一化的低分位，默认 1")
    ap.add_argument("--gen-high-percentile", type=float, default=99.0,
                    help="生成深度归一化的高分位，默认 99")
    args = ap.parse_args()

    model = None
    if args.depth in GEN_MODES:
        from ultralytics import YOLO
        if not Path(args.depth_weights).is_file():
            raise FileNotFoundError(f"生成深度权重不存在: {args.depth_weights}")
        print(f"载入生成深度模型 {args.depth_weights}")
        model = YOLO(args.depth_weights)

    out_root = DS_ROOT / (args.out_name or f"hand_r2_{args.depth}")

    # 第一步：把三个 session 的可用帧全部收集起来
    pool = []
    per_session = {}
    for session in TRAIN_SESSIONS + [TEST_SESSION]:
        stems = list_labeled(session, args.depth)
        per_session[session] = len(stems)
        base = RAW / session
        perm = PERM[session]
        dep_dir = base / ("out_npy_filtered" if args.depth == "filtered" else "npy")
        for stem in stems:
            ts = stem[len("color_"):] if stem.startswith("color_") else stem
            box, kps = read_label(base / "image" / "labels" / (stem + ".txt"), perm)
            pool.append({
                "session": session,
                "stem": stem,
                "img": base / "image" / (stem + ".jpg"),
                "npy": dep_dir / ("depth_" + ts + ".npy"),
                "label_text": format_label(box, kps),
            })

    train_pool = [p for p in pool if p["session"] in TRAIN_SESSIONS]
    test_items = [p for p in pool if p["session"] == TEST_SESSION]

    # 第二步：训练池里按固定间隔抽验证帧，抽中的从训练集拿掉，同一帧不会两边都出现
    val_items = [p for i, p in enumerate(train_pool) if i % VAL_EVERY == 0][:VAL_COUNT]
    val_keys = {p["session"] + "/" + p["stem"] for p in val_items}
    train_items = [p for p in train_pool if p["session"] + "/" + p["stem"] not in val_keys]

    print("=" * 66)
    print(f"数据集 {out_root.name}    第 4 通道: {args.depth}")
    print(f"  {DEPTH_DESC[args.depth]}")
    print(f"  clip 区间 {args.low:.0f} ~ {args.high:.0f} mm   1 值 = {(args.high-args.low)/254:.2f} mm")
    print("-" * 66)
    for session, count in per_session.items():
        role = "test" if session == TEST_SESSION else "train+val"
        print(f"  {session:<20} {count:>4} 帧   {role}")
    print("-" * 66)
    print(f"  train {len(train_items):>4} 帧 / val {len(val_items):>4} 帧 / test {len(test_items):>4} 帧")
    print("=" * 66)

    if len(val_items) != VAL_COUNT:
        print(f"⚠ 验证集只有 {len(val_items)} 帧，少于目标的 {VAL_COUNT} 帧")
    if args.check:
        print("--check：只统计，未写任何文件")
        return

    # 第三步：清空旧目录再写，避免上一次的残留帧混进来
    if out_root.exists():
        shutil.rmtree(out_root)
    for split, items in (("train", train_items), ("val", val_items), ("test", test_items)):
        write_split(out_root, split, items, args.depth, args.low, args.high,
                    model, args.gen_low_percentile, args.gen_high_percentile)

    build_yaml(out_root, out_root / "rgb" / "data_rgb.yaml", 3, False)
    build_yaml(out_root, out_root / "rgbd" / "data_rgbd.yaml", 4, True)

    report = {
        "dataset": out_root.name,
        "purpose": "第二轮基准：训两人（s1+s3）、验证两人、测第三人（s5）",
        "depth_mode": args.depth,
        "depth_desc": DEPTH_DESC[args.depth],
        "sessions": {s: {"labeled": n} for s, n in per_session.items()},
        "splits": {"train": len(train_items), "val": len(val_items), "test": len(test_items)},
        "keypoint_perm": {name: perm for name, perm in PERM.items()},
        "depth": {
            "source": (
                "yolo26n-depth.pt 生成（整张，1%/99% 分位归一化）" if args.depth == "gen"
                else "洞以外真实 npy、洞里对齐后的生成深度" if args.depth == "fuse"
                else "out_npy_filtered" if args.depth == "filtered"
                else "npy（原生）"
            ),
            "low": args.low,
            "high": args.high,
            "encoding": (
                "gen: ch4 = 1 + (g-p1)/(p99-p1)*254（四舍五入）；"
                "fuse: 真实值按下方编码，洞里 clip(a*g+b,1,255)，a/b 由洞外最小二乘拟合"
                if args.depth in GEN_MODES
                else "ch4 = 1 + (clip(d,low,high)-low)*254/(high-low)，截断取整"
            ),
            "invalid": "d==0 或 d==65535 -> ch4 = 0（gen 模式没有洞，整张都有值）",
            "gen_weights": args.depth_weights if args.depth in GEN_MODES else None,
            "gen_percentile": ([args.gen_low_percentile, args.gen_high_percentile]
                               if args.depth in GEN_MODES else None),
        },
        "kpt_shape": [KPT, 3],
        "class": CLASS_NAME,
        "val_rule": f"训练池按时间顺序每隔 {VAL_EVERY} 帧抽 1 帧，取前 {VAL_COUNT} 帧",
    }
    (out_root / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

    print(f"已生成 {out_root}")


if __name__ == "__main__":
    main()
