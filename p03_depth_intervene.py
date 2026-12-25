r"""P03-A：固定权重、只改推理输入的深度真实性全局干预。

本文件只负责 P03-A 的全局实验，不做训练、不重写模型、不修改现有数据。
正式产物统一落在 ``runs/p03_global/<run_id>/``；smoke 使用 ``smoke_`` 前缀的
独立 run_id，目录与正式 run 分开。所有输出都由运行命令时显式指定 mode 才产生。

只读数据级函数（``apply_condition``、``reconstruct_fused_ch4`` 等）不依赖
torch/ultralytics，也不加载权重，单元测试可直接 import 本文件。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SIBLING = REPO.parent
DATASETS = SIBLING / "Resource" / "hand_back" / "datasets"
REAL_ROOT = DATASETS / "hand_r2" / "rgbd"
REAL_IMAGES = REAL_ROOT / "images"
LABELS = REAL_ROOT / "labels"
FUSE_IMAGES = DATASETS / "hand_r2_fuse" / "rgbd" / "images"
GEN_IMAGES = DATASETS / "hand_r2_gen" / "rgbd" / "images"
TRAIN_R2 = SIBLING / "yolov8_rgbd_detection" / "runs" / "pose" / "runs" / "train_r2"
B01_DIR = REPO / "runs" / "b01"
B01_SUMMARY = B01_DIR / "summary"
OUT_ROOT = REPO / "runs" / "p03_global"
EVAL_SCRIPT = SIBLING / "yolov8_rgbd_detection" / "YJJ_Pose_Scripts" / "04_eval" / "eval_rgb_vs_rgbd_nme.py"

SPLIT = "val"
EXPECTED_IMAGES = 30
KEYPOINT_COUNT = 7
EXPECTED_VISIBLE_POINTS = 210
CONF = 0.05
IMGSZ = 640
MATCH_IOU = 0.50
SEEDS = (0, 1, 2)
KINDS = ("best", "last")
GROUPS = ("E120", "A", "B", "C", "D")
OFFSETS = (5, 10, 15)
AUX_IMAGES = {"A": FUSE_IMAGES, "B": REAL_IMAGES, "C": GEN_IMAGES, "D": FUSE_IMAGES}
GROUP_MODES = {"E120": 4, "A": "nogen", "B": "full", "C": "full", "D": "full"}
CONDITIONS = ("T0", "T0-R", "T1", "T2", "T3", "T4", "T5", "T6")
OFFSET_CONDITIONS = ("T1", "T2", "T3", "T6")
FIVE_CHANNEL_CONDITIONS = ("T2", "T3", "T4", "T5", "T6")
GROUP_CONDITIONS = {
    "E120": ("T0", "T0-R", "T1"),
    "A": ("T0", "T0-R", "T1", "T2", "T3", "T4"),
    "B": ("T0", "T0-R", "T1", "T2", "T3", "T4"),
    "C": ("T0", "T0-R", "T1", "T2", "T3", "T4"),
    "D": ("T0", "T0-R", "T1", "T2", "T3", "T4", "T5", "T6"),
}
CONDITION_DEFINITIONS = {
    "T0": "original receiver input; model sees original array",
    "T0-R": "independent full copy of T0; no channel changed; repeat inference",
    "T1": "fourth channel replaced by donor fourth; RGB and fifth unchanged",
    "T2": "fifth channel replaced by donor fifth; RGB and fourth unchanged",
    "T3": "fourth and fifth both replaced by same donor; RGB unchanged",
    "T4": "fifth channel all zero; RGB and fourth unchanged",
    "T5": "D only: inside receiver holes set fifth to 0; outside fifth preserved",
    "T6": "D only: inside receiver holes use donor pure generated depth; outside fifth preserved",
}
# 固定浮点容差：在运行前写入 run_config.json，不随结果调整。
NME_ATOL = 1.0e-6
KPT_PX_ATOL = 1.0e-4
COORD_ATOL = 1.0e-3
BOX_ATOL = 1.0e-3
IOU_ATOL = 1.0e-5
CONF_ATOL = 1.0e-5
TOLERANCES = {
    "nme_abs": NME_ATOL,
    "kpt_px_abs": KPT_PX_ATOL,
    "coord_abs_px": COORD_ATOL,
    "box_abs_px": BOX_ATOL,
    "iou_abs": IOU_ATOL,
    "confidence_abs": CONF_ATOL,
    "note": "kpt_px_abs covers 4-decimal historical CSV; coords/box measured on float32 pose output",
}


class ConditionError(ValueError):
    """非法条件、错误输入形状或缺失通道。"""


class P03Error(RuntimeError):
    failure_status = "FAILED"


class InvariantError(P03Error):
    failure_status = "FAILED_INVARIANT"


class FusionConsistencyError(InvariantError):
    failure_status = "FAILED_FUSION_CONSISTENCY"


class BaselineMismatchError(P03Error):
    failure_status = "FAILED_BASELINE"


class NegativeControlError(P03Error):
    failure_status = "FAILED_NEGATIVE_CONTROL"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def weight_path(group: str, seed: int, kind: str) -> Path:
    """按 B01/训练目录的固定约定定位权重，不搜索、不取最新文件。"""
    if group == "E120":
        return TRAIN_R2 / f"e120_26_s{seed}" / "weights" / f"{kind}.pt"
    if group == "A":
        return TRAIN_R2 / f"s8_nogen_26_s{seed}" / "weights" / f"{kind}.pt"
    if group == "D":
        return TRAIN_R2 / f"s8_dhca_26_s{seed}" / "weights" / f"{kind}.pt"
    if group in ("B", "C"):
        return B01_DIR / group / f"s{seed}" / "train" / "weights" / f"{kind}.pt"
    raise ConditionError(f"未知模型组: {group}")


def _validate_uint8_image(array: np.ndarray, name: str) -> None:
    if not isinstance(array, np.ndarray) or array.dtype != np.uint8:
        raise ConditionError(f"{name} 必须是 uint8 numpy 数组")
    if array.ndim != 3 or array.shape[0] <= 0 or array.shape[1] <= 0 or array.shape[2] not in (4, 5):
        raise ConditionError(f"{name} 必须是 HxWx4 或 HxWx5，收到 {getattr(array, 'shape', None)}")


def _validate_depth_channel(array: np.ndarray, name: str) -> None:
    if not isinstance(array, np.ndarray) or array.dtype != np.uint8 or array.ndim != 2 or array.size == 0:
        raise ConditionError(f"{name} 必须是二维非空 uint8 数组，收到 {getattr(array, 'shape', None)}")


def depth_abs_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """uint8 深度差先升到 int32，避免 0/255 相减回绕。"""
    if a.shape != b.shape:
        raise ConditionError(f"深度差数组形状不同: {a.shape} vs {b.shape}")
    return np.abs(a.astype(np.int32) - b.astype(np.int32))


def donor_permutation(n: int, offset: int) -> list[int]:
    if n < 2 or not (0 < offset < n):
        raise ConditionError(f"非法 donor 置换: n={n}, offset={offset}")
    perm = [(i + offset) % n for i in range(n)]
    if sorted(perm) != list(range(n)) or any(i == j for i, j in enumerate(perm)):
        raise ConditionError(f"donor 置换无效: offset={offset}")
    return perm


def build_donor_map(stems: Iterable[str], offsets: Iterable[int] = OFFSETS) -> list[dict[str, Any]]:
    names = sorted(str(s) for s in stems)
    if len(names) != len(set(names)):
        raise ConditionError("donor 名单存在重复 stem")
    rows: list[dict[str, Any]] = []
    for offset in offsets:
        offset = int(offset)
        perm = donor_permutation(len(names), offset)
        for i, j in enumerate(perm):
            rows.append({
                "receiver_stem": names[i],
                "donor_stem": names[j],
                "offset": offset,
                "receiver_index": i,
                "donor_index": j,
            })
    return rows


def check_fused_outside_equal(real_ch4: np.ndarray, fused_ch4: np.ndarray) -> dict[str, Any]:
    _validate_depth_channel(real_ch4, "real_ch4")
    _validate_depth_channel(fused_ch4, "fused_ch4")
    if real_ch4.shape != fused_ch4.shape:
        raise ConditionError(f"real/fused 形状不同: {real_ch4.shape} vs {fused_ch4.shape}")
    hole = real_ch4 == 0
    outside = ~hole
    mismatch = outside & (fused_ch4 != real_ch4)
    return {
        "outside_equal": int(np.count_nonzero(mismatch)) == 0,
        "outside_mismatch_px": int(np.count_nonzero(mismatch)),
        "hole_px": int(np.count_nonzero(hole)),
        "outside_px": int(np.count_nonzero(outside)),
    }


def reconstruct_fused_ch4(real_ch4: np.ndarray, gen_ch4: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """按 build_hand_r2.py:fuse_ch4 的同一算法重建融合第四路。

    real_ch4 是接收帧 hand_r2 的第四路，gen_ch4 是对应 hand_r2_gen 的第四路。
    该函数只重放数据构建期的确定性归一化/最小二乘/四舍五入流程，不训练新模型。
    """
    _validate_depth_channel(real_ch4, "real_ch4")
    _validate_depth_channel(gen_ch4, "gen_ch4")
    if real_ch4.shape != gen_ch4.shape:
        raise ConditionError(f"real/gen 形状不同: {real_ch4.shape} vs {gen_ch4.shape}")
    hole = real_ch4 == 0
    stats: dict[str, Any] = {
        "hole_px": int(np.count_nonzero(hole)),
        "fit_ok": False,
        "fit_mode": "none",
        "a": None,
        "b": None,
    }
    if not hole.any():
        stats.update(fit_ok=True, fit_mode="no_hole")
        return real_ch4.copy(), stats
    valid = ~hole
    if int(np.count_nonzero(valid)) < 50:
        stats.update(fit_mode="gen_unaligned", reason="valid_px<50")
        return np.clip(gen_ch4.astype(np.float64), 1, 255).astype(np.uint8), stats
    xs = gen_ch4[valid].astype(np.float64)
    ys = real_ch4[valid].astype(np.float64)
    if float(xs.std()) < 1e-6:
        stats.update(fit_mode="real_copy", reason="gen_constant")
        return real_ch4.copy(), stats
    a, b = np.polyfit(xs, ys, 1)
    aligned = np.clip(np.rint(a * gen_ch4.astype(np.float64) + b), 1, 255)
    out = real_ch4.copy()
    out[hole] = aligned[hole].astype(np.uint8)
    stats.update(fit_ok=True, fit_mode="affine", a=float(a), b=float(b))
    return out, stats


def check_t6_self(real_ch4: np.ndarray, gen_ch4: np.ndarray, fused_ch4: np.ndarray) -> dict[str, Any]:
    """数据级 T6-SELF：用接收帧自己的纯生成值重建融合并逐位比较。

    SELF 只验证结果可重建性；它不能替代对 hand_r2_gen / hand_r2_fuse
    源文件的 SHA-256 指纹核验。
    """
    _validate_depth_channel(fused_ch4, "fused_ch4")
    rebuilt, stats = reconstruct_fused_ch4(real_ch4, gen_ch4)
    if rebuilt.shape != fused_ch4.shape:
        raise ConditionError(f"fused 形状不同: {rebuilt.shape} vs {fused_ch4.shape}")
    mismatch = int(np.count_nonzero(rebuilt != fused_ch4))
    out = dict(stats)
    out.update({"self_equal": mismatch == 0, "self_mismatch_px": mismatch})
    return out


def _require_fused_consistent(receiver: np.ndarray) -> None:
    check = check_fused_outside_equal(receiver[:, :, 3], receiver[:, :, 4])
    if not check["outside_equal"]:
        raise FusionConsistencyError(
            f"D 第五路洞外与第四路不一致: mismatch={check['outside_mismatch_px']} px; 停止 T5/T6"
        )


def apply_condition(
        receiver: np.ndarray,
        condition: str,
        donor: np.ndarray | None = None,
        *,
        receiver_gen: np.ndarray | None = None,
        donor_gen: np.ndarray | None = None,
) -> np.ndarray:
    """对接收帧返回独立的结果数组；永远不原地修改 receiver。

    receiver: HxWx4 或 HxWx5 uint8 [B,G,R,real_d(,aux_d)].
    donor: 与 receiver 同形状的 donor 帧；T1/T2/T3 必填.
    receiver_gen/donor_gen: hand_r2_gen 的二维第四路；T6 必填.
    T0 返回 receiver 本身（完全复用原输入）；其余条件返回新数组（T0-R 也复制）.
    """
    _validate_uint8_image(receiver, "receiver")
    if condition not in CONDITIONS:
        raise ConditionError(f"不支持的条件: {condition}")
    if condition in FIVE_CHANNEL_CONDITIONS and receiver.shape[2] != 5:
        raise ConditionError(f"{condition} 需要五通道输入，收到 {receiver.shape}")
    if condition in ("T1", "T2", "T3"):
        if donor is None:
            raise ConditionError(f"{condition} 需要 donor")
        _validate_uint8_image(donor, "donor")
        if donor.shape != receiver.shape:
            raise ConditionError(f"donor/receiver 形状不同: {donor.shape} vs {receiver.shape}")
        if condition in ("T2", "T3") and donor.shape[2] != 5:
            raise ConditionError(f"{condition} 需要五通道 donor，收到 {donor.shape}")
    if condition == "T0":
        return receiver
    if condition == "T0-R":
        return receiver.copy()
    if condition == "T1":
        out = receiver.copy()
        out[:, :, 3] = donor[:, :, 3]
        return out
    if condition == "T2":
        out = receiver.copy()
        out[:, :, 4] = donor[:, :, 4]
        return out
    if condition == "T3":
        out = receiver.copy()
        out[:, :, 3] = donor[:, :, 3]
        out[:, :, 4] = donor[:, :, 4]
        return out
    if condition == "T4":
        out = receiver.copy()
        out[:, :, 4] = 0
        return out
    if condition == "T5":
        _require_fused_consistent(receiver)
        hole = receiver[:, :, 3] == 0
        out = receiver.copy()
        out[:, :, 4][hole] = 0
        return out
    # T6
    _require_fused_consistent(receiver)
    if receiver_gen is None or donor_gen is None:
        raise ConditionError("T6 需要 receiver_gen 和 donor_gen（hand_r2_gen 第四路）")
    _validate_depth_channel(receiver_gen, "receiver_gen")
    _validate_depth_channel(donor_gen, "donor_gen")
    h, w = receiver.shape[:2]
    if receiver_gen.shape != (h, w) or donor_gen.shape != (h, w):
        raise ConditionError(
            f"T6 生成通道形状必须为 {(h, w)}，收到 receiver_gen={receiver_gen.shape}, donor_gen={donor_gen.shape}"
        )
    self_check = check_t6_self(receiver[:, :, 3], receiver_gen, receiver[:, :, 4])
    if not self_check["self_equal"]:
        raise FusionConsistencyError(
            f"T6-SELF 不能逐位重建融合图: mismatch={self_check['self_mismatch_px']} px; 停止 T6"
        )
    hole = receiver[:, :, 3] == 0
    out = receiver.copy()
    if not hole.any():
        return out
    mode = self_check["fit_mode"]
    if mode == "affine":
        aligned = np.clip(
            np.rint(float(self_check["a"]) * donor_gen.astype(np.float64) + float(self_check["b"])),
            1, 255,
        ).astype(np.uint8)
        out[:, :, 4][hole] = aligned[hole]
    elif mode == "gen_unaligned":
        aligned = np.clip(donor_gen.astype(np.float64), 1, 255).astype(np.uint8)
        out[:, :, 4][hole] = aligned[hole]
    elif mode == "real_copy":
        # 生成无起伏时，原融合构建回退到真实值；T6 也按同一回退保持洞内不变。
        pass
    else:
        raise FusionConsistencyError(f"T6 无法处理融合拟合模式: {mode}")
    return out


def assert_condition_invariants(
        receiver: np.ndarray,
        result: np.ndarray,
        condition: str,
        donor: np.ndarray | None = None,
) -> None:
    """静态输入不变量；失败直接抛错，调用方不得继续推理。"""
    _validate_uint8_image(receiver, "receiver")
    _validate_uint8_image(result, "result")
    if result.shape != receiver.shape:
        raise InvariantError(f"{condition} 输出形状变了: {receiver.shape} -> {result.shape}")
    if not np.array_equal(result[:, :, :3], receiver[:, :, :3]):
        raise InvariantError(f"{condition} 改动了 RGB")
    if condition in ("T0", "T0-R"):
        if not np.array_equal(result, receiver):
            raise InvariantError(f"{condition} 不应改动任何通道")
    elif condition == "T1":
        if donor is None or not np.array_equal(result[:, :, 3], donor[:, :, 3]):
            raise InvariantError("T1 第四路不是 donor 第四路")
        if receiver.shape[2] == 5 and not np.array_equal(result[:, :, 4], receiver[:, :, 4]):
            raise InvariantError("T1 改动了第五路")
    elif condition == "T2":
        if not np.array_equal(result[:, :, 3], receiver[:, :, 3]):
            raise InvariantError("T2 改动了第四路")
        if donor is None or not np.array_equal(result[:, :, 4], donor[:, :, 4]):
            raise InvariantError("T2 第五路不是 donor 第五路")
    elif condition == "T3":
        if donor is None or not (
            np.array_equal(result[:, :, 3], donor[:, :, 3])
            and np.array_equal(result[:, :, 4], donor[:, :, 4])
        ):
            raise InvariantError("T3 第四/第五路不是同一 donor")
    elif condition == "T4":
        if not np.array_equal(result[:, :, 3], receiver[:, :, 3]):
            raise InvariantError("T4 改动了第四路")
        if np.any(result[:, :, 4] != 0):
            raise InvariantError("T4 第五路未全零")
    elif condition == "T5":
        hole = receiver[:, :, 3] == 0
        if not np.array_equal(result[:, :, 3], receiver[:, :, 3]):
            raise InvariantError("T5 改动了第四路")
        if np.any(result[:, :, 4][~hole] != receiver[:, :, 4][~hole]):
            raise InvariantError("T5 改动了洞外第五路")
        if np.any(result[:, :, 4][hole] != 0):
            raise InvariantError("T5 洞内第五路未清零")
    elif condition == "T6":
        hole = receiver[:, :, 3] == 0
        if not np.array_equal(result[:, :, 3], receiver[:, :, 3]):
            raise InvariantError("T6 改动了第四路")
        if np.any(result[:, :, 4][~hole] != receiver[:, :, 4][~hole]):
            raise InvariantError("T6 改动了洞外第五路")
    else:
        raise ConditionError(f"不支持的条件: {condition}")
    # T1/T3 的第四路取自 donor，洞掩码必须跟随 donor；其余条件应保留 receiver 洞掩码。
    if condition in ("T1", "T3"):
        if donor is None:
            raise InvariantError(f"{condition} 缺少 donor")
        expected_hole = donor[:, :, 3] == 0
        mask_source = "donor"
    else:
        expected_hole = receiver[:, :, 3] == 0
        mask_source = "receiver"
    if not np.array_equal(result[:, :, 3] == 0, expected_hole):
        raise InvariantError(f"{condition} 改变了洞掩码（应与 {mask_source} 一致）")


def condition_change_stats(receiver: np.ndarray, result: np.ndarray) -> dict[str, Any]:
    """计算逐像素变化统计；所有差值先在安全的有符号整型/浮点上算。"""
    _validate_uint8_image(receiver, "receiver")
    _validate_uint8_image(result, "result")
    if result.shape != receiver.shape:
        raise ConditionError(f"stats 形状不同: {receiver.shape} vs {result.shape}")
    total = int(receiver.shape[0] * receiver.shape[1])
    real_diff = depth_abs_diff(result[:, :, 3], receiver[:, :, 3])
    aux_diff = depth_abs_diff(result[:, :, 4], receiver[:, :, 4]) if receiver.shape[2] == 5 else None
    hole_orig = receiver[:, :, 3] == 0
    hole_new = result[:, :, 3] == 0
    changed_any = np.any(result != receiver, axis=2)
    total_changed_px = int(np.count_nonzero(changed_any))
    hole_orig_nonzero_px = (
        int(np.count_nonzero((receiver[:, :, 4] != 0) & hole_orig))
        if receiver.shape[2] == 5 else None
    )
    aux_outside_mismatch_px = (
        int(np.count_nonzero((receiver[:, :, 4] != receiver[:, :, 3]) & ~hole_orig))
        if receiver.shape[2] == 5 else None
    )
    out: dict[str, Any] = {
        "orig_hole_px": int(np.count_nonzero(hole_orig)),
        "hole_orig_nonzero_px": hole_orig_nonzero_px,
        "total_changed_px": total_changed_px,
        "total_changed_pct": 100.0 * total_changed_px / total,
        "aux_outside_mismatch_px": aux_outside_mismatch_px,
        "rgb_bit_equal": bool(np.array_equal(result[:, :, :3], receiver[:, :, :3])),
        "real_changed_px": int(np.count_nonzero(real_diff)),
        "real_changed_pct": 100.0 * float(np.count_nonzero(real_diff)) / total,
        "real_mean_abs_depth_diff": float(real_diff.mean()),
        "hole_mask_changed_px": int(np.count_nonzero(hole_orig != hole_new)),
        "hole_mask_changed_pct": 100.0 * float(np.count_nonzero(hole_orig != hole_new)) / total,
        "changed_in_hole_px": int(np.count_nonzero(changed_any & hole_orig)),
        "changed_outside_hole_px": int(np.count_nonzero(changed_any & ~hole_orig)),
    }
    if aux_diff is None:
        out.update({
            "aux_changed_px": None,
            "aux_changed_pct": None,
            "aux_mean_abs_depth_diff": None,
            "max_depth_diff": int(real_diff.max()) if real_diff.size else 0,
        })
    else:
        out.update({
            "aux_changed_px": int(np.count_nonzero(aux_diff)),
            "aux_changed_pct": 100.0 * float(np.count_nonzero(aux_diff)) / total,
            "aux_mean_abs_depth_diff": float(aux_diff.mean()),
            "max_depth_diff": int(max(real_diff.max(initial=0), aux_diff.max(initial=0))),
        })
    return out


def _read_rgbd4(path: Path) -> np.ndarray:
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(f"四通道图读取失败: {path}")
    _validate_uint8_image(arr, str(path))
    if arr.shape[2] != 4:
        raise ConditionError(f"需要四通道图，收到 {arr.shape}: {path}")
    return arr


def _csv_list(text: str | None) -> list[str] | None:
    if text is None:
        return None
    values = [part.strip() for part in str(text).split(",") if part.strip()]
    if not values:
        raise ConditionError("列表参数不能为空")
    return list(dict.fromkeys(values))


def _parse_int_list(text: str | None, name: str) -> list[int] | None:
    values = _csv_list(text)
    if values is None:
        return None
    result: list[int] = []
    for value in values:
        try:
            result.append(int(value))
        except ValueError as exc:
            raise ConditionError(f"--{name} 需要整数列表，收到 {value!r}") from exc
    if len(result) != len(set(result)):
        raise ConditionError(f"--{name} 有重复值")
    return result


def resolve_selection(args: argparse.Namespace) -> dict[str, Any]:
    groups_arg = _csv_list(args.groups)
    groups = list(GROUPS) if groups_arg is None else groups_arg
    bad_groups = [g for g in groups if g not in GROUPS]
    if bad_groups:
        raise ConditionError(f"未知 --groups: {bad_groups}")
    seeds_arg = _parse_int_list(args.seeds, "seeds")
    seeds = list(SEEDS) if seeds_arg is None else sorted(seeds_arg)
    if any(s not in SEEDS for s in seeds):
        raise ConditionError(f"--seeds 只能是 {SEEDS} 的非空子集，收到 {seeds}")
    kinds_arg = _csv_list(args.kinds)
    kinds = list(KINDS) if kinds_arg is None else kinds_arg
    bad_kinds = [k for k in kinds if k not in KINDS]
    if bad_kinds:
        raise ConditionError(f"--kinds 只能是 {KINDS} 的非空子集，收到 {bad_kinds}")
    offsets_arg = _parse_int_list(args.offsets, "offsets")
    offsets = list(OFFSETS) if offsets_arg is None else sorted(offsets_arg)
    if not offsets or any(o not in OFFSETS for o in offsets):
        raise ConditionError(f"--offsets 只能是 {OFFSETS} 的非空子集，收到 {offsets}")
    conditions_arg = _csv_list(args.conditions)
    if conditions_arg is not None:
        bad_conditions = [c for c in conditions_arg if c not in CONDITIONS]
        if bad_conditions:
            raise ConditionError(f"未知 --conditions: {bad_conditions}")
    if args.mode == "smoke":
        if args.limit is None or not (1 <= args.limit <= EXPECTED_IMAGES):
            raise ConditionError("smoke 必须显式给出 --limit，范围 1..30")
        if len(groups) != 1 or len(seeds) != 1 or len(kinds) != 1:
            raise ConditionError("smoke 必须只指定一个 group、一个 seed、一个 kind")
        if args.limit == EXPECTED_IMAGES:
            raise ConditionError("smoke 的 --limit 必须小于 30；正式全量请用 --mode run")
        if not args.run_id or not args.run_id.startswith("smoke_"):
            raise ConditionError("smoke 必须提供以 smoke_ 开头的独立 --run-id")
    elif args.mode == "run":
        if args.limit is not None:
            raise ConditionError("正式 run 禁止使用 --limit，必须使用完整 30 帧")
        if not args.run_id or args.run_id.startswith("smoke_"):
            raise ConditionError("正式 run 必须提供不以 smoke_ 开头的独立 --run-id")
    elif args.mode in ("audit", "summary"):
        if not args.run_id:
            raise ConditionError(f"{args.mode} 必须提供 --run-id")
        if args.mode == "audit" and args.limit is not None:
            raise ConditionError("audit 不能使用 --limit")
    elif args.mode == "plan":
        if args.limit is not None:
            raise ConditionError("plan 不能使用 --limit")
    run_id = args.run_id
    if run_id is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
        raise ConditionError(f"run-id 含非法字符: {run_id!r}")
    return {
        "groups": groups,
        "seeds": seeds,
        "kinds": kinds,
        "offsets": offsets,
        "requested_conditions": conditions_arg,
        "limit": args.limit,
    }


def conditions_for_group(group: str, requested: list[str] | None) -> list[str]:
    allowed = GROUP_CONDITIONS[group]
    if requested is None:
        return list(allowed)
    invalid = [c for c in requested if c not in allowed]
    if invalid:
        raise ConditionError(f"{group} 不支持条件 {invalid}")
    wanted = set(requested)
    return [c for c in allowed if c in wanted]


def with_baselines(conditions: list[str]) -> list[str]:
    wanted = set(conditions)
    wanted.update(("T0", "T0-R"))
    return [c for c in CONDITIONS if c in wanted]


def expand_condition_specs(conditions: Iterable[str], offsets: Iterable[int]) -> list[tuple[str, int | None]]:
    wanted = [c for c in CONDITIONS if c in set(conditions)]
    specs: list[tuple[str, int | None]] = []
    for condition in wanted:
        if condition in OFFSET_CONDITIONS:
            for offset in offsets:
                specs.append((condition, int(offset)))
        else:
            specs.append((condition, None))
    return specs


def plan_model_slots(selection: dict[str, Any]) -> list[dict[str, Any]]:
    slots: list[dict[str, Any]] = []
    for group in selection["groups"]:
        for seed in selection["seeds"]:
            for kind in selection["kinds"]:
                slots.append({
                    "group": group,
                    "seed": int(seed),
                    "kind": kind,
                    "mode": GROUP_MODES[group],
                    "path": weight_path(group, int(seed), kind),
                })
    return slots


def select_eval_stems(E8: Any, group: str) -> list[str]:
    aux = REAL_IMAGES if group == "E120" else AUX_IMAGES[group]
    stems = E8.paired_stems(REAL_IMAGES, aux, LABELS, SPLIT, EXPECTED_IMAGES)
    if len(stems) != EXPECTED_IMAGES:
        raise P03Error(f"{group} val 名单数 {len(stems)} != {EXPECTED_IMAGES}")
    return list(stems)


def _set_eval_roots(E8: Any, group: str) -> None:
    if group == "E120":
        return
    E8.apply_roots(
        real_images=str(REAL_IMAGES),
        gen_images=str(AUX_IMAGES[group]),
        labels_root=str(LABELS),
        kpt=KEYPOINT_COUNT,
    )


def read_group_array(E8: Any, group: str, stem: str) -> np.ndarray:
    if group == "E120":
        arr = _read_rgbd4(REAL_IMAGES / SPLIT / f"{stem}.png")
        return arr
    _set_eval_roots(E8, group)
    arr, _real = E8.read_5ch(stem, SPLIT)
    _validate_uint8_image(arr, f"{group}/{stem}")
    if arr.shape[2] != 5:
        raise ConditionError(f"{group} 输入不是五通道: {arr.shape}")
    return arr


def read_gen_channel(stem: str) -> np.ndarray:
    arr = _read_rgbd4(GEN_IMAGES / SPLIT / f"{stem}.png")
    return arr[:, :, 3].copy()


def load_group_arrays(E8: Any, group: str, stems: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    _set_eval_roots(E8, group)
    images = {stem: read_group_array(E8, group, stem) for stem in stems}
    gen_channels = {stem: read_gen_channel(stem) for stem in stems} if group == "D" else None
    return images, gen_channels


def load_labels(E8: Any, stems: list[str]) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for stem in stems:
        first = cv2.imread(str(REAL_IMAGES / SPLIT / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        if first is None:
            raise FileNotFoundError(REAL_IMAGES / SPLIT / f"{stem}.png")
        h, w = first.shape[:2]
        gt = E8.ev.load_pose_label(LABELS / SPLIT / f"{stem}.txt", w, h)
        if len(gt["keypoints"]) != KEYPOINT_COUNT:
            raise P03Error(f"{stem} GT 关键点数 {len(gt['keypoints'])} != {KEYPOINT_COUNT}")
        labels[stem] = gt
    return labels


def make_model(E8: Any, slot: dict[str, Any], device: str | None) -> tuple[Any, list[Any]]:
    path = Path(slot["path"])
    if not path.is_file():
        raise FileNotFoundError(f"权重不存在: {path}")
    model = E8.YOLO(str(path), task="pose")
    if device is not None:
        model.overrides["device"] = device
    layers = model.model.model
    group = slot["group"]
    if group == "E120":
        if isinstance(layers[0], E8.s8_dh_ca.CleanStemCacheWrapper):
            raise P03Error(f"E120 权重误为 S8 wrapper: {path}")
        conv = getattr(layers[0], "conv", None)
        weight = getattr(conv, "weight", None)
        if weight is None or int(weight.shape[1]) != 4:
            raise P03Error(f"E120 权重不是四通道输入: {path}")
    else:
        expected_mode = GROUP_MODES[group]
        expected_types = {
            0: E8.s8_dh_ca.CleanStemCacheWrapper,
            16: E8.s8_dh_ca.DepthHoleCoordAttnWrapper,
            19: E8.s8_dh_ca.DepthHoleCoordAttnWrapper,
        }
        for idx, cls in expected_types.items():
            layer = layers[idx]
            if not isinstance(layer, cls):
                raise P03Error(f"{group} 层{idx} 不是 {cls.__name__}: {path}")
            if getattr(layer, "s8_mode", "full") != expected_mode:
                raise P03Error(f"{group} 层{idx} 模式不是 {expected_mode}: {path}")
    return model, layers


def evaluate_one(
        E8: Any,
        model: Any,
        image: np.ndarray,
        gt: dict[str, Any],
        group: str,
) -> dict[str, Any]:
    if group == "E120":
        result = E8.ev.run_pose_model(model, image, CONF, IMGSZ)
    else:
        result = E8.infer_np(model, image, CONF, IMGSZ)
    pred = E8.ev.find_best_prediction(result, gt["box"], MATCH_IOU)
    record: dict[str, Any] = {
        "matched": bool(pred["matched"]),
        "iou": pred["iou"],
        "pred_index": pred["index"],
        "confidence": pred["confidence"],
        "pred_box_x1": None, "pred_box_y1": None, "pred_box_x2": None, "pred_box_y2": None,
        "bbox_diag": float(np.hypot(*(gt["box"][2:] - gt["box"][:2]))),
        "nme": None,
        "valid_visible_points": None,
        "valid_error_points": 0,
    }
    gt_k = gt["keypoints"]
    record["valid_visible_points"] = int(np.count_nonzero(gt_k[:, 2] > 0))
    for k in range(KEYPOINT_COUNT):
        record[f"pred_k{k}_x"] = None
        record[f"pred_k{k}_y"] = None
        record[f"gt_k{k}_x"] = float(gt_k[k, 0])
        record[f"gt_k{k}_y"] = float(gt_k[k, 1])
        record[f"gt_k{k}_v"] = float(gt_k[k, 2])
        record[f"k{k}_px"] = None
        record[f"k{k}_norm"] = None
    if pred["box"] is not None:
        box = pred["box"]
        record["pred_box_x1"] = float(box[0])
        record["pred_box_y1"] = float(box[1])
        record["pred_box_x2"] = float(box[2])
        record["pred_box_y2"] = float(box[3])
    if not pred["matched"]:
        return record
    pred_k = pred["keypoints"]
    nme_result = E8.ev.calculate_nme(gt["box"], gt["keypoints"], pred_k)
    record["nme"] = float(nme_result["nme"])
    kpx = E8.ev.extract_keypoint_pixel_errors(nme_result, KEYPOINT_COUNT)
    norm = [None] * KEYPOINT_COUNT
    for idx, value in zip(nme_result["valid_indices"], nme_result["normalized_errors"]):
        if 0 <= int(idx) < KEYPOINT_COUNT:
            norm[int(idx)] = float(value)
    valid_errors = 0
    for k in range(KEYPOINT_COUNT):
        record[f"pred_k{k}_x"] = float(pred_k[k, 0])
        record[f"pred_k{k}_y"] = float(pred_k[k, 1])
        record[f"k{k}_px"] = None if kpx[k] is None else float(kpx[k])
        record[f"k{k}_norm"] = norm[k]
        if kpx[k] is not None:
            valid_errors += 1
    record["valid_error_points"] = valid_errors
    return record


PER_IMAGE_BASE_FIELDS = [
    "group", "seed", "kind", "condition", "offset", "receiver", "donor",
    "matched", "iou", "pred_index", "confidence",
    "pred_box_x1", "pred_box_y1", "pred_box_x2", "pred_box_y2",
    "bbox_diag", "nme", "valid_visible_points", "valid_error_points",
]
PER_IMAGE_KEYPOINT_FIELDS = []
for _k in range(KEYPOINT_COUNT):
    PER_IMAGE_KEYPOINT_FIELDS.extend([
        f"pred_k{_k}_x", f"pred_k{_k}_y",
        f"gt_k{_k}_x", f"gt_k{_k}_y", f"gt_k{_k}_v",
        f"k{_k}_px", f"k{_k}_norm",
    ])
PER_IMAGE_KEYPOINT_FIELDS += [f"pred_shift_k{k}_px" for k in range(KEYPOINT_COUNT)]
PER_IMAGE_FIELDS = PER_IMAGE_BASE_FIELDS + PER_IMAGE_KEYPOINT_FIELDS

INPUT_AUDIT_FIELDS = [
    "group", "condition", "offset", "receiver", "donor", "orig_hole_px",
    "hole_orig_nonzero_px", "total_changed_px", "total_changed_pct",
    "aux_outside_mismatch_px",
    "rgb_bit_equal",
    "real_changed_px", "real_changed_pct", "real_mean_abs_diff",
    "aux_changed_px", "aux_changed_pct", "aux_mean_abs_diff",
    "max_depth_diff", "hole_mask_changed_px", "hole_mask_changed_pct",
    "changed_in_hole_px", "changed_outside_hole_px",
    "fused_outside_equal", "t6_self_equal",
]
SANITY_FIELDS = [
    "check", "group", "seed", "kind", "condition", "offset",
    "passed", "observed", "expected", "tolerance", "detail",
]
DONOR_FIELDS = ["receiver_stem", "donor_stem", "offset", "receiver_index", "donor_index"]
SUMMARY_FIELDS_BASE = [
    "group", "seed", "kind", "condition", "offset",
    "total_frames", "matched", "missed", "match_rate", "valid_points",
    "common_with_t0", "newly_missed_count", "newly_missed_frames",
    "mean_nme_matched_only", "t0_mean_nme_common", "condition_mean_nme_common",
    "nme_delta_mean", "nme_delta_median", "nme_delta_std",
    "relative_change_pct",
]
SUMMARY_FIELDS = (
    SUMMARY_FIELDS_BASE
    + [f"k{k}_px_matched_only_mean" for k in range(KEYPOINT_COUNT)]
    + [f"delta_px_k{k}_mean" for k in range(KEYPOINT_COUNT)]
    + [f"delta_px_k{k}_median" for k in range(KEYPOINT_COUNT)]
    + [f"pred_shift_k{k}_mean" for k in range(KEYPOINT_COUNT)]
    + [f"pred_shift_k{k}_median" for k in range(KEYPOINT_COUNT)]
    + ["hit_delta_vs_t0", "newly_missed_receivers"]
)
PAIRED_DELTA_FIELDS = (
    ["group", "seed", "kind", "condition", "offset", "receiver", "donor",
     "t0_matched", "condition_matched", "both_matched",
     "newly_missed", "newly_matched", "original_nme", "condition_nme",
     "delta_nme", "relative_change_pct"]
    + [f"orig_k{k}_px" for k in range(KEYPOINT_COUNT)]
    + [f"cond_k{k}_px" for k in range(KEYPOINT_COUNT)]
    + [f"delta_px_k{k}" for k in range(KEYPOINT_COUNT)]
    + [f"pred_shift_k{k}_px" for k in range(KEYPOINT_COUNT)]
)
SEED_AGG_FIELDS = (
    ["group", "kind", "condition", "offset", "n_seeds",
     "s0_nme_delta_mean", "s1_nme_delta_mean", "s2_nme_delta_mean",
     "seed_mean_nme_delta", "seed_std_nme_delta", "seed_median_nme_delta",
     "positive_seed_count", "negative_seed_count", "zero_seed_count",
     "same_direction_count", "consistent_3of3",
     "mean_hit_delta", "mean_common_with_t0"]
    + [f"seed_mean_delta_px_k{k}" for k in range(KEYPOINT_COUNT)]
    + [f"seed_mean_pred_shift_k{k}" for k in range(KEYPOINT_COUNT)]
)


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str], *, overwrite: bool = False) -> None:
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in ("true", "1", "yes")


def _maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    return float(text)


def _parse_offset(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if text == "" else int(text)


def parse_per_image_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    float_fields = [
        "iou", "confidence", "pred_box_x1", "pred_box_y1", "pred_box_x2", "pred_box_y2",
        "bbox_diag", "nme",
    ]
    for k in range(KEYPOINT_COUNT):
        float_fields += [
            f"pred_k{k}_x", f"pred_k{k}_y", f"gt_k{k}_x", f"gt_k{k}_y", f"gt_k{k}_v",
            f"k{k}_px", f"k{k}_norm", f"pred_shift_k{k}_px",
        ]
    for raw in rows:
        row = dict(raw)
        row["seed"] = int(row["seed"])
        row["offset"] = _parse_offset(row.get("offset"))
        row["matched"] = _as_bool(row.get("matched"))
        row["valid_visible_points"] = int(row["valid_visible_points"])
        row["valid_error_points"] = int(row["valid_error_points"])
        row["pred_index"] = None if row.get("pred_index") in (None, "") else int(row["pred_index"])
        for field in float_fields:
            if field in row:
                row[field] = _maybe_float(row[field])
        parsed.append(row)
    return parsed


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list, tuple)) else str(value)


def add_sanity(
        rows: list[dict[str, Any]],
        check: str,
        passed: bool,
        *,
        group: Any = "",
        seed: Any = "",
        kind: Any = "",
        condition: Any = "",
        offset: Any = "",
        observed: Any = "",
        expected: Any = "",
        tolerance: Any = "",
        detail: Any = "",
) -> None:
    row = {field: "" for field in SANITY_FIELDS}
    row.update({
        "check": check,
        "group": "" if group is None else group,
        "seed": "" if seed is None else seed,
        "kind": "" if kind is None else kind,
        "condition": "" if condition is None else condition,
        "offset": "" if offset is None else offset,
        "passed": bool(passed),
        "observed": _json_text(observed),
        "expected": _json_text(expected),
        "tolerance": _json_text(tolerance),
        "detail": _json_text(detail),
    })
    rows.append(row)


def _numeric_field_max_diff(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    a_by = {r["receiver"]: r for r in a_rows}
    b_by = {r["receiver"]: r for r in b_rows}
    keys = sorted(set(a_by) | set(b_by))
    values: list[float] = []
    presence_mismatch: list[str] = []
    for key in keys:
        av = a_by.get(key, {}).get(field)
        bv = b_by.get(key, {}).get(field)
        if av is None and bv is None:
            continue
        if av is None or bv is None:
            presence_mismatch.append(f"{key}:{field}")
            continue
        values.append(abs(float(av) - float(bv)))
    return {
        "max_abs_diff": max(values) if values else 0.0,
        "presence_mismatch": len(presence_mismatch),
        "presence_examples": presence_mismatch[:5],
    }


def compare_eval_sets(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """比较两组条件结果：命中状态、目标框、预测点、NME、逐点像素误差。"""
    a_by = {r["receiver"]: r for r in a_rows}
    b_by = {r["receiver"]: r for r in b_rows}
    keys = sorted(set(a_by) | set(b_by))
    missing = [k for k in keys if k not in a_by or k not in b_by]
    match_mismatch: list[str] = []
    index_mismatch: list[str] = []
    for key in keys:
        if key in missing:
            continue
        a, b = a_by[key], b_by[key]
        if bool(a["matched"]) != bool(b["matched"]):
            match_mismatch.append(key)
        if a.get("pred_index") != b.get("pred_index"):
            index_mismatch.append(key)
    fields = {
        "nme": _numeric_field_max_diff(a_rows, b_rows, "nme"),
        "kpx": {"max_abs_diff": 0.0, "presence_mismatch": 0, "presence_examples": []},
        "box": {"max_abs_diff": 0.0, "presence_mismatch": 0, "presence_examples": []},
        "coord": {"max_abs_diff": 0.0, "presence_mismatch": 0, "presence_examples": []},
        "iou": _numeric_field_max_diff(a_rows, b_rows, "iou"),
        "confidence": _numeric_field_max_diff(a_rows, b_rows, "confidence"),
    }
    for k in range(KEYPOINT_COUNT):
        for group_name, name, tol in (("kpx", f"k{k}_px", KPT_PX_ATOL), ("coord", f"pred_k{k}_x", COORD_ATOL),
                                      ("coord", f"pred_k{k}_y", COORD_ATOL)):
            diff = _numeric_field_max_diff(a_rows, b_rows, name)
            fields[group_name]["max_abs_diff"] = max(fields[group_name]["max_abs_diff"], diff["max_abs_diff"])
            fields[group_name]["presence_mismatch"] += diff["presence_mismatch"]
            if diff["presence_examples"]:
                fields[group_name]["presence_examples"].extend(diff["presence_examples"][:2])
    for field in ("pred_box_x1", "pred_box_y1", "pred_box_x2", "pred_box_y2"):
        diff = _numeric_field_max_diff(a_rows, b_rows, field)
        fields["box"]["max_abs_diff"] = max(fields["box"]["max_abs_diff"], diff["max_abs_diff"])
        fields["box"]["presence_mismatch"] += diff["presence_mismatch"]
    passed = (
        not missing and not match_mismatch and not index_mismatch
        and fields["nme"]["presence_mismatch"] == 0
        and fields["kpx"]["presence_mismatch"] == 0
        and fields["box"]["presence_mismatch"] == 0
        and fields["coord"]["presence_mismatch"] == 0
        and fields["iou"]["presence_mismatch"] == 0
        and fields["confidence"]["presence_mismatch"] == 0
        and fields["nme"]["max_abs_diff"] <= NME_ATOL
        and fields["kpx"]["max_abs_diff"] <= KPT_PX_ATOL
        and fields["box"]["max_abs_diff"] <= BOX_ATOL
        and fields["coord"]["max_abs_diff"] <= COORD_ATOL
        and fields["iou"]["max_abs_diff"] <= IOU_ATOL
        and fields["confidence"]["max_abs_diff"] <= CONF_ATOL
    )
    return {
        "passed": passed,
        "missing_receivers": missing,
        "match_mismatch": match_mismatch,
        "pred_index_mismatch": index_mismatch,
        "fields": fields,
    }


def _history_dir(slot: dict[str, Any]) -> Path:
    return B01_DIR / slot["group"] / f"s{slot['seed']}" / "val" / slot["kind"]


def expected_history_config(group: str) -> dict[str, Any]:
    return {
        "channels": 5,
        "kpt": KEYPOINT_COUNT,
        "split": SPLIT,
        "expected_count": EXPECTED_IMAGES,
        "total_images": EXPECTED_IMAGES,
        "conf": CONF,
        "imgsz": IMGSZ,
        "match_iou": MATCH_IOU,
        "expected_mode": GROUP_MODES[group],
        "zero_real": False,
        "zero_gen": False,
    }


def load_history(slot: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    directory = _history_dir(slot)
    per_path = directory / "per_image.csv"
    sum_path = directory / "summary.csv"
    cfg_path = directory / "run_config.json"
    for path in (per_path, sum_path, cfg_path):
        if not path.is_file():
            errors.append(f"缺少历史评测文件: {path}")
    if errors:
        return None, errors
    try:
        per_rows = _read_csv(per_path)
        sum_rows = _read_csv(sum_path)
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, [f"读取历史记录失败 {directory}: {exc}"]
    return {"dir": str(directory), "per_image": per_rows, "summary": sum_rows, "config": cfg}, errors


def inspect_history_static(slot: dict[str, Any], stems: list[str]) -> tuple[dict[str, Any] | None, list[str]]:
    hist, errors = load_history(slot)
    if hist is None:
        return None, errors
    group, kind = slot["group"], slot["kind"]
    cfg = hist["config"]
    for key, expected in expected_history_config(group).items():
        if cfg.get(key) != expected:
            errors.append(f"{group}/{slot['seed']}/{kind} config {key}={cfg.get(key)!r}, 期望 {expected!r}")
    for key, expected in (
        ("real_images", REAL_IMAGES),
        ("gen_images", AUX_IMAGES[group]),
        ("labels_root", LABELS),
    ):
        try:
            got = Path(str(cfg.get(key, ""))).resolve()
            exp = expected.resolve()
            if got != exp:
                errors.append(f"{group}/{slot['seed']}/{kind} config {key}={got}, 期望 {exp}")
        except Exception as exc:
            errors.append(f"{group}/{slot['seed']}/{kind} config {key} 路径非法: {exc}")
    per_rows = hist["per_image"]
    names = [r.get("image", "") for r in per_rows]
    if sorted(names) != sorted(stems):
        errors.append(f"{group}/{slot['seed']}/{kind} per_image 名单与当前 val 名单不一致")
    if len(per_rows) != EXPECTED_IMAGES:
        errors.append(f"{group}/{slot['seed']}/{kind} per_image 行数 {len(per_rows)} != {EXPECTED_IMAGES}")
    matched_col = f"{kind}_matched"
    nme_col = f"{kind}_nme"
    total_valid = 0
    for row in per_rows:
        if not _as_bool(row.get(matched_col)):
            errors.append(f"{group}/{slot['seed']}/{kind} 历史帧未命中: {row.get('image')}")
        if nme_col not in row:
            errors.append(f"{group}/{slot['seed']}/{kind} per_image 缺 {nme_col} 列")
        for k in range(KEYPOINT_COUNT):
            if f"{kind}_k{k}_px" in row and str(row.get(f"{kind}_k{k}_px", "")).strip() != "":
                total_valid += 1
    if len(hist["summary"]) != 1:
        errors.append(f"{group}/{slot['seed']}/{kind} summary 行数 {len(hist['summary'])} != 1")
    else:
        srow = hist["summary"][0]
        if int(srow.get("matched", -1)) != EXPECTED_IMAGES or int(srow.get("total", -1)) != EXPECTED_IMAGES:
            errors.append(f"{group}/{slot['seed']}/{kind} 历史命中 {srow.get('matched')}/{srow.get('total')} 非 30/30")
    if total_valid != EXPECTED_VISIBLE_POINTS:
        errors.append(f"{group}/{slot['seed']}/{kind} 历史有效关键点 {total_valid} != {EXPECTED_VISIBLE_POINTS}")
    return hist, errors


def compare_baseline_to_history(
        slot: dict[str, Any],
        current_rows: list[dict[str, Any]],
        hist: dict[str, Any],
        *,
        limited: bool,
) -> dict[str, Any]:
    kind = slot["kind"]
    hist_by = {r["image"]: r for r in hist["per_image"]}
    cur_by = {r["receiver"]: r for r in current_rows if r["condition"] == "T0"}
    keys = sorted(cur_by)
    missing_hist = [k for k in keys if k not in hist_by]
    if missing_hist:
        return {"passed": False, "reason": "history missing receiver", "missing": missing_hist}
    match_mismatch: list[str] = []
    max_nme = 0.0
    max_kpx = 0.0
    presence = 0
    valid_current = 0
    valid_hist = 0
    cur_nmes: list[float] = []
    hist_nmes: list[float] = []
    for key in keys:
        cur = cur_by[key]
        hrow = hist_by[key]
        if bool(cur["matched"]) != _as_bool(hrow.get(f"{kind}_matched")):
            match_mismatch.append(key)
        if cur["matched"]:
            hnme = _maybe_float(hrow.get(f"{kind}_nme"))
            if hnme is None:
                presence += 1
            else:
                max_nme = max(max_nme, abs(float(cur["nme"]) - hnme))
                cur_nmes.append(float(cur["nme"]))
                hist_nmes.append(hnme)
            for k in range(KEYPOINT_COUNT):
                hpx = _maybe_float(hrow.get(f"{kind}_k{k}_px"))
                cpx = cur[f"k{k}_px"]
                if hpx is None or cpx is None:
                    if (hpx is None) != (cpx is None):
                        presence += 1
                else:
                    max_kpx = max(max_kpx, abs(float(cpx) - hpx))
        valid_current += int(cur["valid_error_points"])
        valid_hist += sum(
            1 for k in range(KEYPOINT_COUNT)
            if str(hrow.get(f"{kind}_k{k}_px", "")).strip() != ""
        )
    current_count = len(keys)
    hist_matched = sum(1 for key in keys if _as_bool(hist_by[key].get(f"{kind}_matched")))
    cur_matched = sum(1 for key in keys if cur_by[key]["matched"])
    cur_mean = float(statistics.fmean(cur_nmes)) if cur_nmes else None
    hist_mean = float(statistics.fmean(hist_nmes)) if hist_nmes else None
    mean_ok = (
        cur_mean is not None and hist_mean is not None
        and abs(cur_mean - hist_mean) <= NME_ATOL
    )
    full = current_count == EXPECTED_IMAGES and not limited
    if not full:
        mean_ok = bool(cur_mean is not None and hist_mean is not None and abs(cur_mean - hist_mean) <= NME_ATOL)
    full_ok = True
    if full:
        srow = hist["summary"][0]
        full_ok = (
            int(srow.get("matched", -1)) == cur_matched
            and int(srow.get("total", -1)) == current_count
            and int(srow.get("matched", -1)) == EXPECTED_IMAGES
        )
        if cur_mean is not None:
            full_ok = full_ok and abs(cur_mean - float(srow["nme"])) <= NME_ATOL
    passed = (
        not match_mismatch and presence == 0
        and max_nme <= NME_ATOL and max_kpx <= KPT_PX_ATOL
        and mean_ok and full_ok
        and valid_current == valid_hist
        and cur_matched == hist_matched
    )
    return {
        "passed": passed,
        "limited": limited,
        "n": current_count,
        "max_abs_nme_diff": max_nme,
        "max_abs_kpx_diff": max_kpx,
        "presence_mismatch": presence,
        "match_mismatch": match_mismatch,
        "current_matched": cur_matched,
        "history_matched": hist_matched,
        "valid_points_current": valid_current,
        "valid_points_history": valid_hist,
        "current_mean_nme": cur_mean,
        "history_mean_nme": hist_mean,
        "full_30_ok": full_ok,
        "tolerances": {"nme_abs": NME_ATOL, "kpt_px_abs": KPT_PX_ATOL},
    }


def _hash_path_list(paths: Iterable[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def compute_data_fingerprints(groups: list[str], stems: list[str]) -> dict[str, Any]:
    real_files = [REAL_IMAGES / SPLIT / f"{s}.png" for s in stems]
    label_files = [LABELS / SPLIT / f"{s}.txt" for s in stems]
    result: dict[str, Any] = {
        "hand_r2_images": _hash_path_list(real_files, DATASETS),
        "hand_r2_labels": _hash_path_list(label_files, DATASETS),
    }
    needed = {g for g in groups if g != "E120"}
    if "D" in needed:
        needed.add("C")
    for group in sorted(needed):
        aux_root = AUX_IMAGES[group]
        aux_files = [aux_root / SPLIT / f"{s}.png" for s in stems]
        result[f"aux_{group}"] = _hash_path_list(aux_files, DATASETS)
    if "D" in groups:
        gen_files = [GEN_IMAGES / SPLIT / f"{s}.png" for s in stems]
        result["hand_r2_gen_for_t6"] = _hash_path_list(gen_files, DATASETS)
    return result


def runtime_info(E8: Any, device: str | None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device_arg": device if device is not None else "auto(ultralytics default)",
        "ultralytics": getattr(E8, "_LOCKED_VERSION", None),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["cuda_version"] = torch.version.cuda
            info["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as exc:
        info["torch_error"] = str(exc)
    return info


def dependency_fingerprints() -> dict[str, str]:
    paths = [
        Path(__file__).resolve(),
        REPO / "eval_s8.py",
        REPO / "s8_dh_ca.py",
        REPO / "collect_b01.py",
        EVAL_SCRIPT,
        REPO / "build_hand_r2.py",
    ]
    return {str(p): sha256_file(p) for p in paths if p.is_file()}


def load_b01_reference() -> dict[tuple[str, int, str], dict[str, str]]:
    path = B01_SUMMARY / "runs.csv"
    if not path.is_file():
        raise FileNotFoundError(f"缺少 B01 权重指纹表: {path}")
    refs: dict[tuple[str, int, str], dict[str, str]] = {}
    for row in _read_csv(path):
        key = (row["group"], int(row["seed"]), row["kind"])
        refs[key] = row
    return refs


def _gate_values(t5_ok: bool, t6_ok: bool, reason5: str = "", reason6: str = "") -> dict[str, dict[str, Any]]:
    gates: dict[str, dict[str, Any]] = {}
    gates["T5"] = {"status": "READY" if t5_ok else "BLOCKED"}
    if not t5_ok:
        gates["T5"]["reason"] = reason5
    gates["T6"] = {"status": "READY" if t6_ok else "BLOCKED"}
    if not t6_ok:
        gates["T6"]["reason"] = reason6 or reason5
    return gates


def static_audit(E8: Any, selection: dict[str, Any]) -> dict[str, Any]:
    """不加载模型、不推理的静态审计（骨架/指纹/名单/历史配置/T5/T6数据门）。"""
    checks: list[dict[str, Any]] = []
    issues: list[str] = []
    slots = plan_model_slots(selection)
    groups = list(selection["groups"])
    stems_by_group: dict[str, list[str]] = {}
    histories: dict[tuple[str, int, str], dict[str, Any]] = {}

    try:
        refs = load_b01_reference()
    except Exception as exc:
        refs = {}
        issues.append(str(exc))
        add_sanity(checks, "b01_runs_csv", False, observed="", expected="readable", detail=str(exc))

    # 名单、可见点与原始文件完整性
    for group in groups:
        try:
            stems = select_eval_stems(E8, group)
            stems_by_group[group] = stems
            visible = 0
            for stem in stems:
                img = cv2.imread(str(REAL_IMAGES / SPLIT / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
                if img is None or img.ndim != 3 or img.shape[2] != 4 or img.dtype != np.uint8:
                    raise ConditionError(f"手背原图不是 4 通道 uint8: {stem}")
                gt = E8.ev.load_pose_label(LABELS / SPLIT / f"{stem}.txt", img.shape[1], img.shape[0])
                if len(gt["keypoints"]) != KEYPOINT_COUNT:
                    raise P03Error(f"{stem} GT关键点数 != {KEYPOINT_COUNT}")
                visible += int(np.count_nonzero(gt["keypoints"][:, 2] > 0))
            add_sanity(
                checks, "dataset_list", len(stems) == EXPECTED_IMAGES,
                group=group, observed=f"{len(stems)} stems", expected=EXPECTED_IMAGES,
            )
            add_sanity(
                checks, "visible_gt_points", visible == EXPECTED_VISIBLE_POINTS,
                group=group, observed=visible, expected=EXPECTED_VISIBLE_POINTS,
            )
            if len(stems) != EXPECTED_IMAGES or visible != EXPECTED_VISIBLE_POINTS:
                issues.append(f"{group} val 名单/可见点不符: {len(stems)} stems, {visible} visible")
        except Exception as exc:
            issues.append(f"{group} 数据名单检查失败: {exc}")
            add_sanity(checks, "dataset_list", False, group=group, detail=str(exc))

    # 权重与历史记录
    for slot in slots:
        path = Path(slot["path"])
        group, seed, kind = slot["group"], slot["seed"], slot["kind"]
        if not path.is_file():
            issues.append(f"权重缺失: {path}")
            add_sanity(checks, "weight_exists", False, group=group, seed=seed, kind=kind,
                       observed="", expected=str(path))
            continue
        try:
            digest = sha256_file(path)
            slot["sha256"] = digest
        except Exception as exc:
            issues.append(f"权重不可读: {path}: {exc}")
            add_sanity(checks, "weight_sha256", False, group=group, seed=seed, kind=kind, detail=str(exc))
            continue
        if group == "E120":
            add_sanity(checks, "weight_exists", True, group=group, seed=seed, kind=kind,
                       observed=digest, expected="no historical fingerprint (new T0)")
        else:
            ref = refs.get((group, seed, kind))
            expected_sha = None if ref is None else str(ref.get("sha256", "")).lower()
            ok = bool(expected_sha) and expected_sha == digest.lower()
            add_sanity(
                checks, "weight_sha256", ok, group=group, seed=seed, kind=kind,
                observed=digest, expected=expected_sha or "missing in runs.csv",
            )
            if not ok:
                issues.append(f"权重 SHA-256 不符或缺少记录: {group}/s{seed}/{kind} {path}")
            if group in stems_by_group:
                hist, hist_errors = inspect_history_static(slot, stems_by_group[group])
                add_sanity(
                    checks, "history_static", not hist_errors, group=group, seed=seed, kind=kind,
                    observed=f"{len(hist_errors)} errors", expected="0 errors",
                    detail={"errors": hist_errors[:10]},
                )
                if hist_errors:
                    issues.extend(f"{group}/s{seed}/{kind}: {e}" for e in hist_errors[:5])
                elif hist is not None:
                    histories[(group, seed, kind)] = hist

    # collect_b01.admission 与历史 input.json 指纹对照
    admission: dict[str, Any] | None = None
    if any(g != "E120" for g in groups):
        try:
            import collect_b01
            admission = collect_b01.admission()
            for group in groups:
                if group == "E120":
                    continue
                input_path = B01_DIR / group / "s0" / "input.json"
                expected = json.loads(input_path.read_text(encoding="utf-8")).get("fingerprint")
                ok = expected == admission
                add_sanity(
                    checks, "b01_admission_fingerprint", ok, group=group,
                    observed="matched" if ok else "different", expected="input.json fingerprint",
                    detail={"input_json": str(input_path)},
                )
                if not ok:
                    issues.append(f"{group} collect_b01 admission 指纹与 input.json 不一致")
        except Exception as exc:
            issues.append(f"collect_b01.admission 失败: {exc}")
            add_sanity(checks, "b01_admission_fingerprint", False, detail=str(exc))

    # 数据级 T5/T6 门：只适用于 D，不加载模型
    t6_rows: list[dict[str, Any]] = []
    gates: dict[str, dict[str, Any]] = {}
    if "D" in groups and "D" in stems_by_group:
        bad_outside: list[str] = []
        bad_self: list[str] = []
        bad_fit: list[str] = []
        for stem in stems_by_group["D"]:
            try:
                real4 = _read_rgbd4(REAL_IMAGES / SPLIT / f"{stem}.png")
                fused4 = _read_rgbd4(FUSE_IMAGES / SPLIT / f"{stem}.png")
                gen4 = _read_rgbd4(GEN_IMAGES / SPLIT / f"{stem}.png")
                outside = check_fused_outside_equal(real4[:, :, 3], fused4[:, :, 3])
                selfc = check_t6_self(real4[:, :, 3], gen4[:, :, 3], fused4[:, :, 3])
                ok5 = bool(outside["outside_equal"])
                ok6 = ok5 and bool(selfc["self_equal"]) and bool(selfc["fit_ok"])
                if not ok5:
                    bad_outside.append(stem)
                if not selfc["self_equal"]:
                    bad_self.append(stem)
                if not selfc["fit_ok"]:
                    bad_fit.append(stem)
                t6_rows.append({
                    "receiver_stem": stem,
                    "hole_px": selfc["hole_px"],
                    "outside_mismatch_px": outside["outside_mismatch_px"],
                    "outside_equal": ok5,
                    "self_equal": bool(selfc["self_equal"]),
                    "self_mismatch_px": selfc["self_mismatch_px"],
                    "fit_ok": bool(selfc["fit_ok"]),
                    "fit_mode": selfc["fit_mode"],
                    "a": selfc.get("a"),
                    "b": selfc.get("b"),
                    "t5_ready": ok5,
                    "t6_ready": ok6,
                    "reason": "" if ok6 else (
                        "fused outside != real" if not ok5 else
                        "T6-SELF mismatch" if not selfc["self_equal"] else
                        "fusion fit not available"
                    ),
                })
            except Exception as exc:
                issues.append(f"D T5/T6 数据门读取失败 {stem}: {exc}")
                t6_rows.append({"receiver_stem": stem, "reason": str(exc), "t5_ready": False, "t6_ready": False})
        t5_ok = not bad_outside and bool(t6_rows)
        t6_ok = t5_ok and not bad_self and not bad_fit
        reason5 = "" if t5_ok else f"fused outside != real in {len(bad_outside)} frames: {bad_outside[:5]}"
        reason6 = ""
        if not t6_ok:
            bits = []
            if not t5_ok:
                bits.append(reason5)
            if bad_self:
                bits.append(f"T6-SELF mismatch in {len(bad_self)} frames: {bad_self[:5]}")
            if bad_fit:
                bits.append(f"T6 fusion fit unavailable in {len(bad_fit)} frames: {bad_fit[:5]}")
            reason6 = "; ".join(bits)
        gates = _gate_values(t5_ok, t6_ok, reason5, reason6)
        add_sanity(checks, "data_gate_T5", t5_ok, group="D", observed=f"bad_outside={len(bad_outside)}",
                   expected="0", detail=reason5)
        add_sanity(checks, "data_gate_T6", t6_ok, group="D",
                   observed=f"bad_self={len(bad_self)},bad_fit={len(bad_fit)}",
                   expected="0", detail=reason6)
    elif "D" in groups:
        issues.append("D 组名单缺失，无法执行 T5/T6 数据门")
        gates = _gate_values(False, False, "D stems unavailable", "D stems unavailable")

    data_fp: dict[str, Any] = {}
    all_stems = next(iter(stems_by_group.values()), [])
    if all_stems:
        try:
            data_fp = compute_data_fingerprints(groups, all_stems)
        except Exception as exc:
            issues.append(f"数据指纹失败: {exc}")
            add_sanity(checks, "data_fingerprint", False, detail=str(exc))
        else:
            add_sanity(checks, "data_fingerprint", True, observed="sha256 computed",
                       detail=data_fp)

    return {
        "ok": not issues,
        "issues": issues,
        "checks": checks,
        "slots": slots,
        "stems_by_group": stems_by_group,
        "histories": histories,
        "gates": gates,
        "t6_rows": t6_rows,
        "data_fingerprints": data_fp,
        "admission": admission,
    }


def requested_conditions_by_group(selection: dict[str, Any]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for group in selection["groups"]:
        result[group] = with_baselines(
            conditions_for_group(group, selection["requested_conditions"])
        )
    return result


def effective_plan(
        selection: dict[str, Any],
        gates: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """按模型返回应当执行的条件/offset；明确记录被数据门阻塞的条件。"""
    result: dict[str, dict[str, Any]] = {}
    requested_map = requested_conditions_by_group(selection)
    for group in selection["groups"]:
        requested = requested_map[group]
        blocked: list[str] = []
        if group == "D" and gates:
            for condition in ("T5", "T6"):
                if gates.get(condition, {}).get("status") == "BLOCKED" and condition in requested:
                    blocked.append(condition)
        effective_conditions = [c for c in requested if c not in set(blocked)]
        specs = expand_condition_specs(effective_conditions, selection["offsets"])
        requested_specs = expand_condition_specs(requested, selection["offsets"])
        result[group] = {
            "requested_conditions": requested,
            "blocked_conditions": blocked,
            "effective_conditions": effective_conditions,
            "requested_specs": requested_specs,
            "effective_specs": specs,
        }
    return result


def _full_formal_inference_count() -> int:
    full_selection = {
        "groups": list(GROUPS),
        "seeds": list(SEEDS),
        "kinds": list(KINDS),
        "offsets": list(OFFSETS),
        "requested_conditions": None,
        "limit": None,
    }
    plan = effective_plan(full_selection)
    total = 0
    for group, entry in plan.items():
        n_weights = len(SEEDS) * len(KINDS)
        total += n_weights * len(entry["requested_specs"]) * EXPECTED_IMAGES
    return total


def count_plan(selection: dict[str, Any], plan: dict[str, dict[str, Any]]) -> dict[str, Any]:
    frames_per_condition = int(selection["limit"]) if selection["limit"] is not None else EXPECTED_IMAGES
    weights_per_group = len(selection["seeds"]) * len(selection["kinds"])
    by_group: dict[str, Any] = {}
    requested = executable = 0
    for group in selection["groups"]:
        entry = plan[group]
        requested_specs = len(entry["requested_specs"])
        effective_specs = len(entry["effective_specs"])
        req = weights_per_group * requested_specs * frames_per_condition
        eff = weights_per_group * effective_specs * frames_per_condition
        requested += req
        executable += eff
        by_group[group] = {
            "checkpoints": weights_per_group,
            "frames_per_condition": frames_per_condition,
            "requested_condition_runs_per_weight": requested_specs,
            "effective_condition_runs_per_weight": effective_specs,
            "blocked_conditions": entry["blocked_conditions"],
            "requested_inferences": req,
            "executable_inferences": eff,
            "skipped_inferences": req - eff,
        }
    return {
        "formal_full_matrix_inferences": _full_formal_inference_count(),
        "requested_inferences": requested,
        "executable_inferences": executable,
        "skipped_inferences": requested - executable,
        "by_group": by_group,
    }


def generate_input_audit_rows(
        E8: Any,
        selection: dict[str, Any],
        audit: dict[str, Any],
        effective: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """生成数据层输入审计；与 seed/kind 无关，每个 group×条件×接收帧一行。"""
    stems_by_group: dict[str, list[str]] = audit["stems_by_group"]
    gates = audit.get("gates", {})
    t6_by_stem = {row.get("receiver_stem"): row for row in audit.get("t6_rows", [])}
    rows: list[dict[str, Any]] = []
    for group in selection["groups"]:
        stems = stems_by_group.get(group)
        if not stems:
            raise P03Error(f"{group} 无名单，无法生成 input_audit")
        images, gen_channels = load_group_arrays(E8, group, stems)
        index = {stem: i for i, stem in enumerate(stems)}
        for condition, offset in effective[group]["effective_specs"]:
            for stem in stems:
                receiver = images[stem]
                donor = None
                donor_stem = ""
                receiver_gen = None
                donor_gen = None
                if condition in OFFSET_CONDITIONS:
                    if offset is None:
                        raise ConditionError(f"{condition} 缺少 offset")
                    donor_stem = stems[(index[stem] + int(offset)) % len(stems)]
                    donor = images[donor_stem]
                    if group == "D":
                        receiver_gen = gen_channels[stem]
                        donor_gen = gen_channels[donor_stem]
                # T6 不使用 donor 的融合第五路；上面的 donor_gen 仅给 T6 用。
                result = apply_condition(
                    receiver, condition, donor,
                    receiver_gen=receiver_gen, donor_gen=donor_gen,
                )
                assert_condition_invariants(receiver, result, condition, donor)
                stats = condition_change_stats(receiver, result)
                row = {
                    "group": group,
                    "condition": condition,
                    "offset": "" if offset is None else int(offset),
                    "receiver": stem,
                    "donor": donor_stem,
                    "orig_hole_px": stats["orig_hole_px"],
                    "hole_orig_nonzero_px": stats["hole_orig_nonzero_px"],
                    "total_changed_px": stats["total_changed_px"],
                    "total_changed_pct": round(stats["total_changed_pct"], 8),
                    "aux_outside_mismatch_px": stats["aux_outside_mismatch_px"],
                    "rgb_bit_equal": stats["rgb_bit_equal"],
                    "real_changed_px": stats["real_changed_px"],
                    "real_changed_pct": round(stats["real_changed_pct"], 8),
                    "real_mean_abs_diff": stats["real_mean_abs_depth_diff"],
                    "aux_changed_px": stats["aux_changed_px"],
                    "aux_changed_pct": None if stats["aux_changed_pct"] is None else round(stats["aux_changed_pct"], 8),
                    "aux_mean_abs_diff": stats["aux_mean_abs_depth_diff"],
                    "max_depth_diff": stats["max_depth_diff"],
                    "hole_mask_changed_px": stats["hole_mask_changed_px"],
                    "hole_mask_changed_pct": round(stats["hole_mask_changed_pct"], 8),
                    "changed_in_hole_px": stats["changed_in_hole_px"],
                    "changed_outside_hole_px": stats["changed_outside_hole_px"],
                    "fused_outside_equal": (t6_by_stem.get(stem, {}).get("outside_equal")
                                            if group == "D" else ""),
                    "t6_self_equal": (t6_by_stem.get(stem, {}).get("self_equal")
                                      if group == "D" else ""),
                }
                rows.append(row)
    return rows


def attach_prediction_shifts(rows: list[dict[str, Any]]) -> None:
    """以同 group/seed/kind 的 T0 为参照，填 pred_shift_kX_px（独立于误差变化）。"""
    baseline: dict[tuple[str, int, str, str], dict[str, Any]] = {
        (r["group"], int(r["seed"]), r["kind"], r["receiver"]): r
        for r in rows if r["condition"] == "T0"
    }
    for row in rows:
        base = baseline[(row["group"], int(row["seed"]), row["kind"], row["receiver"])]
        for k in range(KEYPOINT_COUNT):
            shift = None
            if base is not None and row["matched"] and base["matched"]:
                x = row.get(f"pred_k{k}_x")
                y = row.get(f"pred_k{k}_y")
                bx = base.get(f"pred_k{k}_x")
                by = base.get(f"pred_k{k}_y")
                if x is not None and y is not None and bx is not None and by is not None:
                    shift = float(math.hypot(float(x) - float(bx), float(y) - float(by)))
            row[f"pred_shift_k{k}_px"] = shift


def build_paired_rows(per_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    baseline: dict[tuple[str, int, str, str], dict[str, Any]] = {
        (r["group"], int(r["seed"]), r["kind"], r["receiver"]): r
        for r in per_rows if r["condition"] == "T0"
    }
    paired: list[dict[str, Any]] = []
    for row in per_rows:
        base = baseline[(row["group"], int(row["seed"]), row["kind"], row["receiver"])]
        t0m = bool(base["matched"])
        cm = bool(row["matched"])
        both = t0m and cm
        out: dict[str, Any] = {
            "group": row["group"],
            "seed": row["seed"],
            "kind": row["kind"],
            "condition": row["condition"],
            "offset": row["offset"],
            "receiver": row["receiver"],
            "donor": row["donor"],
            "t0_matched": t0m,
            "condition_matched": cm,
            "both_matched": both,
            "newly_missed": t0m and not cm,
            "newly_matched": (not t0m) and cm,
            "original_nme": base["nme"] if t0m else None,
            "condition_nme": row["nme"] if cm else None,
            "delta_nme": None,
            "relative_change_pct": None,
        }
        if both and base["nme"] is not None and row["nme"] is not None:
            delta = float(row["nme"]) - float(base["nme"])
            out["delta_nme"] = delta
            if float(base["nme"]) != 0.0:
                out["relative_change_pct"] = 100.0 * delta / float(base["nme"])
        for k in range(KEYPOINT_COUNT):
            op = base.get(f"k{k}_px") if t0m else None
            cp = row.get(f"k{k}_px") if cm else None
            out[f"orig_k{k}_px"] = op
            out[f"cond_k{k}_px"] = cp
            out[f"delta_px_k{k}"] = (
                float(cp) - float(op) if both and op is not None and cp is not None else None
            )
            out[f"pred_shift_k{k}_px"] = row.get(f"pred_shift_k{k}_px") if both else None
        paired.append(out)
    return paired


def _mean_or_none(values: Iterable[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(statistics.fmean(clean)) if clean else None


def _median_or_none(values: Iterable[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(statistics.median(clean)) if clean else None


def _stdev_or_none(values: Iterable[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(statistics.stdev(clean)) if len(clean) >= 2 else None


def build_summary_rows(
        per_rows: list[dict[str, Any]],
        paired_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if paired_rows is None:
        paired_rows = build_paired_rows(per_rows)
    paired_by_row_key = {
        (p["group"], int(p["seed"]), p["kind"], p["condition"], p["offset"], p["receiver"]): p
        for p in paired_rows
    }
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in per_rows:
        key = (row["group"], int(row["seed"]), row["kind"], row["condition"], row["offset"])
        groups.setdefault(key, []).append(row)
    summaries: list[dict[str, Any]] = []
    for key, rows in groups.items():
        group, seed, kind, condition, offset = key
        matched_rows = [r for r in rows if r["matched"]]
        matched = len(matched_rows)
        total = len(rows)
        paired_here = [
            paired_by_row_key[(group, seed, kind, condition, offset, r["receiver"])] for r in rows
        ]
        both_rows = [p for p in paired_here if p["both_matched"]]
        deltas = [p["delta_nme"] for p in both_rows if p["delta_nme"] is not None]
        t0_values = [p["original_nme"] for p in both_rows if p["original_nme"] is not None]
        cond_values = [p["condition_nme"] for p in both_rows if p["condition_nme"] is not None]
        t0_mean = _mean_or_none(t0_values)
        cond_mean = _mean_or_none(cond_values)
        rel_pct = None
        if t0_mean is not None and cond_mean is not None and t0_mean != 0.0:
            rel_pct = 100.0 * (cond_mean - t0_mean) / t0_mean
        new_missed = [p["receiver"] for p in paired_here if p["newly_missed"]]
        t0_matched = sum(1 for p in paired_here if p["t0_matched"])
        row_out: dict[str, Any] = {
            "group": group,
            "seed": seed,
            "kind": kind,
            "condition": condition,
            "offset": offset,
            "total_frames": total,
            "matched": matched,
            "missed": total - matched,
            "match_rate": matched / total if total else None,
            "valid_points": sum(int(r["valid_error_points"]) for r in rows),
            "common_with_t0": len(both_rows),
            "newly_missed_count": len(new_missed),
            "newly_missed_frames": new_missed,
            "mean_nme_matched_only": _mean_or_none(r["nme"] for r in matched_rows),
            "t0_mean_nme_common": t0_mean,
            "condition_mean_nme_common": cond_mean,
            "nme_delta_mean": _mean_or_none(deltas),
            "nme_delta_median": _median_or_none(deltas),
            "nme_delta_std": _stdev_or_none(deltas),
            "relative_change_pct": rel_pct,
            "hit_delta_vs_t0": matched - t0_matched,
            "newly_missed_receivers": ";".join(new_missed),
        }
        for k in range(KEYPOINT_COUNT):
            row_out[f"k{k}_px_matched_only_mean"] = _mean_or_none(
                r.get(f"k{k}_px") for r in matched_rows
            )
            kd = [p.get(f"delta_px_k{k}") for p in both_rows]
            row_out[f"delta_px_k{k}_mean"] = _mean_or_none(kd)
            row_out[f"delta_px_k{k}_median"] = _median_or_none(kd)
            shifts = [p.get(f"pred_shift_k{k}_px") for p in both_rows]
            row_out[f"pred_shift_k{k}_mean"] = _mean_or_none(shifts)
            row_out[f"pred_shift_k{k}_median"] = _median_or_none(shifts)
        summaries.append(row_out)
    return summaries


def build_seed_aggregate(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[Any, ...], dict[int, dict[str, Any]]] = {}
    for row in summary_rows:
        key = (row["group"], row["kind"], row["condition"], row["offset"])
        by_key.setdefault(key, {})[int(row["seed"])] = row
    out_rows: list[dict[str, Any]] = []
    for key, per_seed in by_key.items():
        group, kind, condition, offset = key
        seeds = sorted(per_seed)
        nme_vals = [per_seed[s].get("nme_delta_mean") for s in seeds]
        clean = [v for v in nme_vals if v is not None]
        pos = sum(1 for v in clean if v > 0)
        neg = sum(1 for v in clean if v < 0)
        zero = sum(1 for v in clean if v == 0)
        row: dict[str, Any] = {
            "group": group,
            "kind": kind,
            "condition": condition,
            "offset": offset,
            "n_seeds": len(seeds),
            "s0_nme_delta_mean": per_seed.get(0, {}).get("nme_delta_mean"),
            "s1_nme_delta_mean": per_seed.get(1, {}).get("nme_delta_mean"),
            "s2_nme_delta_mean": per_seed.get(2, {}).get("nme_delta_mean"),
            "seed_mean_nme_delta": _mean_or_none(nme_vals),
            "seed_std_nme_delta": _stdev_or_none(nme_vals),
            "seed_median_nme_delta": _median_or_none(nme_vals),
            "positive_seed_count": pos,
            "negative_seed_count": neg,
            "zero_seed_count": zero,
            "same_direction_count": max(pos, neg),
            "consistent_3of3": bool(len(clean) == 3 and max(pos, neg) == 3),
            "mean_hit_delta": _mean_or_none(per_seed[s].get("hit_delta_vs_t0") for s in seeds),
            "mean_common_with_t0": _mean_or_none(per_seed[s].get("common_with_t0") for s in seeds),
        }
        for k in range(KEYPOINT_COUNT):
            row[f"seed_mean_delta_px_k{k}"] = _mean_or_none(
                per_seed[s].get(f"delta_px_k{k}_mean") for s in seeds
            )
            row[f"seed_mean_pred_shift_k{k}"] = _mean_or_none(
                per_seed[s].get(f"pred_shift_k{k}_mean") for s in seeds
            )
        out_rows.append(row)
    return out_rows


def _sort_key_rows(row: dict[str, Any]) -> tuple[Any, ...]:
    group = row.get("group", "")
    group_index = GROUPS.index(group) if group in GROUPS else 99
    kind_index = KINDS.index(row.get("kind", "")) if row.get("kind") in KINDS else 99
    condition = row.get("condition", "")
    condition_index = CONDITIONS.index(condition) if condition in CONDITIONS else 99
    offset = row.get("offset")
    return group_index, int(row.get("seed", 0)), kind_index, condition_index, -1 if offset is None else int(offset)


def write_summaries(out_dir: Path, *, overwrite: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_path = out_dir / "per_image.csv"
    if not per_path.is_file():
        raise FileNotFoundError(f"缺 per_image.csv，不能汇总: {out_dir}")
    per_rows = parse_per_image_rows(_read_csv(per_path))
    per_rows.sort(key=_sort_key_rows)
    paired_rows = build_paired_rows(per_rows)
    paired_rows.sort(key=_sort_key_rows)
    summary_rows = build_summary_rows(per_rows, paired_rows)
    summary_rows.sort(key=_sort_key_rows)
    seed_rows = build_seed_aggregate(summary_rows)
    seed_rows.sort(key=_sort_key_rows)
    _write_csv(out_dir / "paired_delta.csv", paired_rows, PAIRED_DELTA_FIELDS, overwrite=overwrite)
    _write_csv(out_dir / "summary.csv", summary_rows, SUMMARY_FIELDS, overwrite=overwrite)
    _write_csv(out_dir / "seed_aggregate.csv", seed_rows, SEED_AGG_FIELDS, overwrite=overwrite)
    return summary_rows, paired_rows


T6_SELF_FIELDS = [
    "receiver_stem", "hole_px", "outside_mismatch_px", "outside_equal",
    "self_equal", "self_mismatch_px", "fit_ok", "fit_mode", "a", "b",
    "t5_ready", "t6_ready", "reason",
]


def _write_json(path: Path, obj: dict[str, Any], *, overwrite: bool = True) -> None:
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    # 这里用文本模式写入，不改动本项目其它文件。


def ensure_new_outdir(run_id: str, mode: str) -> Path:
    if mode == "smoke" and not run_id.startswith("smoke_"):
        raise ConditionError("smoke 输出目录必须以 smoke_ 开头")
    if mode == "run" and run_id.startswith("smoke_"):
        raise ConditionError("正式 run 不允许使用 smoke_ 前缀")
    out_dir = OUT_ROOT / run_id
    if out_dir.resolve().parent != OUT_ROOT.resolve():
        raise ConditionError(f"run_id 越出输出根: {run_id}")
    if out_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir


def _config_base(
        args: argparse.Namespace,
        selection: dict[str, Any],
        audit: dict[str, Any],
        effective: dict[str, dict[str, Any]],
        counts: dict[str, Any],
        runtime: dict[str, Any],
        deps: dict[str, str],
        started_at: str,
        status: str,
) -> dict[str, Any]:
    stems_by_group = {
        group: list(stems) for group, stems in audit.get("stems_by_group", {}).items()
    }
    first_stems = sorted(next(iter(stems_by_group.values()), []))
    val_list_sha256 = (
        hashlib.sha256(("\n".join(first_stems) + "\n").encode("utf-8")).hexdigest()
        if first_stems else None
    )
    slots = []
    for slot in audit.get("slots", []):
        slots.append({
            "group": slot["group"], "seed": slot["seed"], "kind": slot["kind"],
            "mode": slot["mode"], "path": str(slot["path"]),
            "sha256": slot.get("sha256"),
        })
    blocked: list[dict[str, Any]] = []
    for group, entry in effective.items():
        for condition in entry["blocked_conditions"]:
            reason = audit.get("gates", {}).get(condition, {}).get("reason", "")
            blocked.append({"group": group, "condition": condition, "reason": reason})
    plan_by_group = {}
    for group, entry in effective.items():
        plan_by_group[group] = {
            "requested_conditions": entry["requested_conditions"],
            "blocked_conditions": entry["blocked_conditions"],
            "effective_conditions": entry["effective_conditions"],
            "requested_specs": [{"condition": c, "offset": o} for c, o in entry["requested_specs"]],
            "effective_specs": [{"condition": c, "offset": o} for c, o in entry["effective_specs"]],
        }
    return {
        "schema": "P03-A-global-intervention-v1",
        "task": "P03-A-1",
        "mode": args.mode,
        "run_id": args.run_id,
        "status": status,
        "complete": False,
        "started_at": started_at,
        "ended_at": None,
        "command": subprocess.list2cmdline([sys.executable] + sys.argv),
        "dataset": {
            "real_root": str(REAL_ROOT),
            "real_images": str(REAL_IMAGES),
            "labels": str(LABELS),
            "aux_images": {k: str(v) for k, v in AUX_IMAGES.items()},
            "gen_images_for_t6": str(GEN_IMAGES),
            "split": SPLIT,
            "expected_images": EXPECTED_IMAGES,
            "keypoints": KEYPOINT_COUNT,
            "expected_visible_points": EXPECTED_VISIBLE_POINTS,
            "val_stems_by_group": stems_by_group,
            "val_list_sha256": val_list_sha256,
            "data_fingerprints": audit.get("data_fingerprints", {}),
            "collect_b01_admission": audit.get("admission"),
        },
        "selection": selection,
        "data_gates": audit.get("gates", {}),
        "evaluation": {
            "conf": CONF, "imgsz": IMGSZ, "match_iou": MATCH_IOU,
            "visibility": ">0", "predictor": "eval_rgb_vs_rgbd_nme.run_pose_model",
            "s8_inference": "eval_s8.infer_np",
        },
        "conditions": CONDITION_DEFINITIONS,
        "group_conditions": GROUP_CONDITIONS,
        "group_modes": GROUP_MODES,
        "offsets": list(OFFSETS),
        "fixed_donor_map": "donor_index = (receiver_index + offset) % 30; see donor_map.csv",
        "float_tolerances": TOLERANCES,
        "weights": slots,
        "plan": {
            "by_group": plan_by_group,
            "blocked_conditions": blocked,
            "counts": counts,
        },
        "runtime": runtime,
        "script_fingerprints": deps,
    }


def _write_audit_artifacts(
        out_dir: Path,
        selection: dict[str, Any],
        audit: dict[str, Any],
        input_audit_rows: list[dict[str, Any]],
        *,
        overwrite: bool = False,
) -> None:
    stems = next(iter(audit["stems_by_group"].values()), [])
    donor_rows = build_donor_map(stems, selection["offsets"]) if stems else []
    _write_csv(out_dir / "donor_map.csv", donor_rows, DONOR_FIELDS, overwrite=overwrite)
    _write_csv(out_dir / "input_audit.csv", input_audit_rows, INPUT_AUDIT_FIELDS, overwrite=overwrite)
    _write_csv(out_dir / "t6_self_check.csv", audit.get("t6_rows", []), T6_SELF_FIELDS, overwrite=overwrite)


def _history_path_in_config(slot: dict[str, Any]) -> str:
    return str(_history_dir(slot))


def _add_condition_checks(
        sanity_rows: list[dict[str, Any]],
        slot: dict[str, Any],
        t0_rows: list[dict[str, Any]],
        t0r_rows: list[dict[str, Any]],
        rows_by_spec: dict[tuple[str, int | None], list[dict[str, Any]]],
) -> None:
    """T0-R 与 nogen 阴性对照；失败会让正式运行停止。"""
    group, seed, kind = slot["group"], slot["seed"], slot["kind"]
    t0r = compare_eval_sets(t0_rows, t0r_rows)
    add_sanity(
        sanity_rows, "t0_repeat", t0r["passed"], group=group, seed=seed, kind=kind,
        observed=t0r, expected="same outputs within frozen tolerance", tolerance=TOLERANCES,
    )
    if not t0r["passed"]:
        raise NegativeControlError(f"T0-R 重复推理超出容差: {group}/s{seed}/{kind}: {t0r}")
    if group != "A":
        return
    t2 = [rows for (cond, _off), rows in rows_by_spec.items() if cond == "T2"]
    t4 = [rows for (cond, _off), rows in rows_by_spec.items() if cond == "T4"]
    if t2:
        cmp = compare_eval_sets(t0_rows, t2[0])
        add_sanity(sanity_rows, "nogen_T2_equals_T0", cmp["passed"], group=group, seed=seed, kind=kind,
                   observed=cmp, expected="", tolerance=TOLERANCES)
        if not cmp["passed"]:
            raise NegativeControlError(f"nogen T2 未等于 T0: {group}/s{seed}/{kind}: {cmp}")
    if t4:
        cmp = compare_eval_sets(t0_rows, t4[0])
        add_sanity(sanity_rows, "nogen_T4_equals_T0", cmp["passed"], group=group, seed=seed, kind=kind,
                   observed=cmp, expected="", tolerance=TOLERANCES)
        if not cmp["passed"]:
            raise NegativeControlError(f"nogen T4 未等于 T0: {group}/{seed}/{kind}: {cmp}")
    for offset in sorted({off for (cond, off) in rows_by_spec if cond == "T3"}):
        if ("T1", offset) not in rows_by_spec:
            continue
        cmp = compare_eval_sets(rows_by_spec[("T1", offset)], rows_by_spec[("T3", offset)])
        add_sanity(sanity_rows, "nogen_T3_equals_T1", cmp["passed"], group=group, seed=seed, kind=kind,
                   condition="T3", offset=offset, observed=cmp, expected="", tolerance=TOLERANCES)
        if not cmp["passed"]:
            raise NegativeControlError(f"nogen T3 未等于 T1(offset={offset}): {group}/s{seed}/{kind}: {cmp}")


def run_condition_for_model(
        E8: Any,
        model: Any,
        slot: dict[str, Any],
        condition: str,
        offset: int | None,
        all_stems: list[str],
        eval_stems: list[str],
        images: dict[str, np.ndarray],
        gen_channels: dict[str, np.ndarray] | None,
        labels: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    group = slot["group"]
    index = {stem: i for i, stem in enumerate(all_stems)}
    n = len(all_stems)
    rows: list[dict[str, Any]] = []
    for stem in eval_stems:
        donor_stem = ""
        donor = None
        receiver_gen = None
        donor_gen = None
        if condition in OFFSET_CONDITIONS:
            if offset is None:
                raise ConditionError(f"{condition} 缺少 offset")
            donor_idx = (index[stem] + int(offset)) % n
            donor_stem = all_stems[donor_idx]
            donor = images[donor_stem]
            if condition == "T6":
                if group != "D" or gen_channels is None:
                    raise ConditionError("T6 只适用于 D 且需要 hand_r2_gen 第四路")
                receiver_gen = gen_channels[stem]
                donor_gen = gen_channels[donor_stem]
        receiver = images[stem]
        result = apply_condition(
            receiver, condition, donor,
            receiver_gen=receiver_gen, donor_gen=donor_gen,
        )
        assert_condition_invariants(receiver, result, condition, donor)
        row: dict[str, Any] = {field: None for field in PER_IMAGE_FIELDS}
        row.update({
            "group": group,
            "seed": int(slot["seed"]),
            "kind": slot["kind"],
            "condition": condition,
            "offset": offset,
            "receiver": stem,
            "donor": donor_stem,
        })
        # 模型永远吃独立副本；即使 predictor 原地处理输入，也不污染原始接收帧或后续条件。
        row.update(evaluate_one(E8, model, result.copy(), labels[stem], group))
        rows.append(row)
    return rows


def _is_full_matrix(selection: dict[str, Any], effective: dict[str, dict[str, Any]]) -> bool:
    if set(selection["groups"]) != set(GROUPS):
        return False
    if set(selection["seeds"]) != set(SEEDS) or set(selection["kinds"]) != set(KINDS):
        return False
    if set(selection["offsets"]) != set(OFFSETS):
        return False
    for group, entry in effective.items():
        if set(entry["requested_conditions"]) != set(GROUP_CONDITIONS[group]):
            return False
    return True


def _update_config(config_path: Path, config: dict[str, Any]) -> None:
    _write_json(config_path, config, overwrite=True)


def execute_run(E8: Any, args: argparse.Namespace, selection: dict[str, Any], audit: dict[str, Any]) -> int:
    """smoke / run 共用执行骨架；audit 已通过才会到这里。"""
    if not audit.get("ok", False):
        raise P03Error("静态审计未通过，拒绝执行 smoke/run")
    effective = effective_plan(selection, audit.get("gates", {}))
    counts = count_plan(selection, effective)
    started_at = now_iso()
    runtime = runtime_info(E8, args.device)
    deps = dependency_fingerprints()
    out_dir = ensure_new_outdir(args.run_id, args.mode)
    config_path = out_dir / "run_config.json"
    config = _config_base(args, selection, audit, effective, counts, runtime, deps, started_at, "RUNNING")
    _write_json(config_path, config, overwrite=True)
    sanity_rows: list[dict[str, Any]] = list(audit.get("checks", []))
    all_rows: list[dict[str, Any]] = []
    try:
        input_audit_rows = generate_input_audit_rows(E8, selection, audit, effective)
        _write_audit_artifacts(out_dir, selection, audit, input_audit_rows, overwrite=False)

        all_stems = next(iter(audit["stems_by_group"].values()))
        labels = load_labels(E8, all_stems)
        slot_by_key = {
            (s["group"], int(s["seed"]), s["kind"]): s for s in audit["slots"]
        }
        limit = int(selection["limit"]) if selection["limit"] is not None else None

        for group in selection["groups"]:
            stems = audit["stems_by_group"][group]
            images, gen_channels = load_group_arrays(E8, group, stems)
            eval_stems = stems[:limit] if limit is not None else stems
            specs = effective[group]["effective_specs"]
            if ("T0", None) not in specs or ("T0-R", None) not in specs:
                raise ConditionError("内部错误：基线条件 T0/T0-R 缺失")
            for seed in selection["seeds"]:
                for kind in selection["kinds"]:
                    slot = slot_by_key[(group, int(seed), kind)]
                    model, _layers = make_model(E8, slot, args.device)
                    rows_by_spec: dict[tuple[str, int | None], list[dict[str, Any]]] = {}

                    t0_rows = run_condition_for_model(
                        E8, model, slot, "T0", None, stems, eval_stems, images, gen_channels, labels
                    )
                    rows_by_spec[("T0", None)] = t0_rows
                    all_rows.extend(t0_rows)
                    if group in ("A", "B", "C", "D"):
                        hist = audit["histories"].get((group, int(seed), kind))
                        if hist is None:
                            raise BaselineMismatchError(f"缺少 {group}/s{seed}/{kind} 历史基线")
                        baseline_cmp = compare_baseline_to_history(
                            slot, t0_rows, hist, limited=limit is not None
                        )
                        add_sanity(
                            sanity_rows, "baseline_history", baseline_cmp["passed"],
                            group=group, seed=seed, kind=kind,
                            observed=baseline_cmp, expected="B01 historical T0 within frozen tolerance",
                            tolerance=TOLERANCES,
                            detail={"history_dir": _history_path_in_config(slot)},
                        )
                        if not baseline_cmp["passed"]:
                            raise BaselineMismatchError(
                                f"{group}/s{seed}/{kind} T0 未复现 B01 val30 历史记录: {baseline_cmp}"
                            )
                    else:
                        add_sanity(
                            sanity_rows, "baseline_new_T0", True, group=group, seed=seed, kind=kind,
                            observed={
                                "matched": sum(1 for r in t0_rows if r["matched"]),
                                "total": len(t0_rows),
                                "mean_nme": _mean_or_none(r["nme"] for r in t0_rows),
                            },
                            expected="E120 has no historical val30 baseline; this is new T0",
                        )

                    t0r_rows = run_condition_for_model(
                        E8, model, slot, "T0-R", None, stems, eval_stems, images, gen_channels, labels
                    )
                    rows_by_spec[("T0-R", None)] = t0r_rows
                    all_rows.extend(t0r_rows)
                    repeat_cmp = compare_eval_sets(t0_rows, t0r_rows)
                    add_sanity(
                        sanity_rows, "t0_repeat", repeat_cmp["passed"],
                        group=group, seed=seed, kind=kind,
                        observed=repeat_cmp, expected="same outputs within frozen tolerance",
                        tolerance=TOLERANCES,
                    )
                    if not repeat_cmp["passed"]:
                        raise NegativeControlError(
                            f"{group}/s{seed}/{kind} T0-R 重复推理超容差: {repeat_cmp}"
                        )

                    for condition, offset in specs:
                        if (condition, offset) in (("T0", None), ("T0-R", None)):
                            continue
                        rows = run_condition_for_model(
                            E8, model, slot, condition, offset, stems, eval_stems,
                            images, gen_channels, labels,
                        )
                        rows_by_spec[(condition, offset)] = rows
                        all_rows.extend(rows)

                    _add_condition_checks(sanity_rows, slot, t0_rows, t0r_rows, rows_by_spec)
                    print(
                        f"完成 {group} s{seed} {kind}: {len(eval_stems)}帧 × "
                        f"{len(effective[group]['effective_specs'])}条件",
                        flush=True,
                    )
                    del model

        if len(all_rows) != counts["executable_inferences"]:
            raise P03Error(
                f"内部计数不符: rows={len(all_rows)}, expected={counts['executable_inferences']}"
            )
        attach_prediction_shifts(all_rows)
        _write_csv(out_dir / "per_image.csv", all_rows, PER_IMAGE_FIELDS, overwrite=False)
        write_summaries(out_dir, overwrite=False)
        _write_csv(out_dir / "sanity_checks.csv", sanity_rows, SANITY_FIELDS, overwrite=False)

        counts["executed_inferences"] = len(all_rows)
        config["counts"] = counts
        config["ended_at"] = now_iso()
        config["audit_issues"] = audit.get("issues", [])
        if args.mode == "smoke":
            config["status"] = (
                "SMOKE_COMPLETE" if counts["skipped_inferences"] == 0 else "SMOKE_PARTIAL_BLOCKED"
            )
            config["complete"] = False
        elif counts["skipped_inferences"] > 0:
            config["status"] = "PARTIAL_BLOCKED"
            config["complete"] = False
        elif not _is_full_matrix(selection, effective):
            config["status"] = "PARTIAL"
            config["complete"] = False
        else:
            config["status"] = "COMPLETE"
            config["complete"] = True
        _update_config(config_path, config)
        print(f"{args.mode} 结束: {config['status']}; outputs={out_dir}; rows={len(all_rows)}")
        return 0
    except Exception as exc:
        config["status"] = getattr(exc, "failure_status", "FAILED")
        config["complete"] = False
        config["ended_at"] = now_iso()
        config["error"] = repr(exc)
        config["executed_rows_before_error"] = len(all_rows)
        try:
            _update_config(config_path, config)
        finally:
            if not (out_dir / "sanity_checks.csv").exists():
                add_sanity(
                    sanity_rows, "run_stopped", False, observed=type(exc).__name__,
                    expected="no exception", detail=str(exc),
                )
                try:
                    _write_csv(out_dir / "sanity_checks.csv", sanity_rows, SANITY_FIELDS, overwrite=False)
                except FileExistsError:
                    pass
        print(f"运行停止（{config['status']}）: {exc}", file=sys.stderr)
        return 1


def _parse_selection_arg_for_summary(args: argparse.Namespace) -> None:
    if args.limit is not None:
        raise ConditionError("summary 不接受 --limit")
    if not args.run_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_id):
        raise ConditionError("summary 需要合法的 --run-id")


def import_eval() -> Any:
    """延迟导入现有评测模块；import 不加载权重、不推理、不创建结果目录。"""
    import eval_s8 as E8
    return E8


def plan_mode(args: argparse.Namespace, selection: dict[str, Any]) -> int:
    effective = effective_plan(selection, None)
    counts = count_plan(selection, effective)
    out_dir = OUT_ROOT / (args.run_id if args.run_id else "<run_id>")
    planned_weights = [
        {
            "group": slot["group"], "seed": slot["seed"], "kind": slot["kind"],
            "mode": slot["mode"], "path": str(slot["path"]),
        }
        for slot in plan_model_slots(selection)
    ]
    payload = {
        "mode": "plan",
        "note": "plan 不加载模型、不推理、不写目录；T5/T6 的实际 READY/BLOCKED 由 audit/run 的数据门决定",
        "run_dir": str(out_dir),
        "dataset": {
            "real_images": str(REAL_IMAGES), "labels": str(LABELS),
            "aux_images": {k: str(v) for k, v in AUX_IMAGES.items()},
            "gen_images_for_t6": str(GEN_IMAGES), "split": SPLIT,
            "expected_images": EXPECTED_IMAGES, "expected_visible_points": EXPECTED_VISIBLE_POINTS,
        },
        "groups": {
            g: {
                "checkpoints": len(selection["seeds"]) * len(selection["kinds"]),
                "condition_specs": [
                    {"condition": c, "offset": o} for c, o in effective[g]["requested_specs"]
                ],
                "condition_runs_per_weight": len(effective[g]["requested_specs"]),
            }
            for g in selection["groups"]
        },
        "weights": planned_weights,
        "counts": counts,
        "tolerances": TOLERANCES,
        "conditions": CONDITION_DEFINITIONS,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def audit_mode(
        E8: Any,
        args: argparse.Namespace,
        selection: dict[str, Any],
        audit: dict[str, Any],
) -> int:
    effective = effective_plan(selection, audit.get("gates", {}))
    counts = count_plan(selection, effective)
    out_dir = ensure_new_outdir(args.run_id, args.mode)
    started = now_iso()
    runtime = runtime_info(E8, args.device)
    deps = dependency_fingerprints()
    input_rows: list[dict[str, Any]] = []
    if audit["ok"]:
        try:
            input_rows = generate_input_audit_rows(E8, selection, audit, effective)
        except Exception as exc:
            audit["ok"] = False
            audit["issues"].append(f"input_audit 不变量失败: {exc}")
            add_sanity(audit["checks"], "input_audit", False, observed=type(exc).__name__,
                       expected="all input invariants pass", detail=str(exc))
    status = "AUDIT_PASS" if audit["ok"] else "AUDIT_FAILED"
    config = _config_base(
        args, selection, audit, effective, counts, runtime, deps, started, status
    )
    config["data_gates"] = audit.get("gates", {})
    config["audit_passed"] = bool(audit["ok"])
    config["audit_issues"] = audit.get("issues", [])
    config["ended_at"] = now_iso()
    config["complete"] = False
    _write_json(out_dir / "run_config.json", config, overwrite=False)
    _write_audit_artifacts(out_dir, selection, audit, input_rows, overwrite=False)
    _write_csv(out_dir / "sanity_checks.csv", audit["checks"], SANITY_FIELDS, overwrite=False)
    print(json.dumps({
        "mode": "audit",
        "run_id": args.run_id,
        "status": status,
        "audit_passed": bool(audit["ok"]),
        "issues": audit.get("issues", []),
        "data_gates": audit.get("gates", {}),
        "counts": counts,
        "run_dir": str(out_dir),
    }, ensure_ascii=False, indent=2))
    return 0 if audit["ok"] else 1


def summary_mode(args: argparse.Namespace) -> int:
    out_dir = OUT_ROOT / args.run_id
    if not out_dir.is_dir():
        raise FileNotFoundError(f"summary 目标目录不存在: {out_dir}")
    summary_rows, paired_rows = write_summaries(out_dir, overwrite=True)
    print(json.dumps({
        "mode": "summary",
        "run_id": args.run_id,
        "summary_rows": len(summary_rows),
        "paired_rows": len(paired_rows),
        "outputs": ["summary.csv", "paired_delta.csv", "seed_aggregate.csv"],
        "run_dir": str(out_dir),
    }, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="P03-A 固定权重全局深度干预（只改推理输入，不训练）"
    )
    parser.add_argument("--mode", required=True, choices=["plan", "audit", "smoke", "run", "summary"],
                        help="必须显式指定；不传 mode 不会默认跑实验")
    parser.add_argument("--groups", default=None, help="逗号分隔，默认 E120,A,B,C,D")
    parser.add_argument("--seeds", default=None, help="逗号分隔，默认 0,1,2")
    parser.add_argument("--kinds", default=None, help="逗号分隔，默认 best,last")
    parser.add_argument("--conditions", default=None,
                        help="逗号分隔条件名；默认按组全部适用条件")
    parser.add_argument("--offsets", default=None, help="逗号分隔，默认 5,10,15")
    parser.add_argument("--limit", type=int, default=None, help="只允许 smoke；小于 30 的帧数")
    parser.add_argument("--run-id", default=None, help="独立输出目录名；smoke 必须以 smoke_ 开头")
    parser.add_argument("--device", default=None, help="传给 Ultralytics 的 device；不传沿用默认")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.mode == "plan":
            selection = resolve_selection(args)
            return plan_mode(args, selection)
        if args.mode == "summary":
            _parse_selection_arg_for_summary(args)
            return summary_mode(args)
        selection = resolve_selection(args)
        E8 = import_eval()
        audit = static_audit(E8, selection)
        if args.mode == "audit":
            return audit_mode(E8, args, selection, audit)
        if not audit["ok"]:
            print("静态审计未通过，拒绝执行 run/smoke：", file=sys.stderr)
            for issue in audit.get("issues", []):
                print(f"  - {issue}", file=sys.stderr)
            return 2
        if args.mode == "run" and args.limit is not None:
            raise ConditionError("正式 run 禁止 --limit")
        return execute_run(E8, args, selection, audit)
    except (ConditionError, FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
