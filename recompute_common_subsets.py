r"""重算文档里两张"共同命中交集"的表，并把结果落成 CSV（补上溯源缺口）。

表 1：docs/归档-第一轮/02 §14 反转实验（四条件都命中的 91 张）
表 2：docs/归档-第一轮/02 §17 置零重训（共同 89 张 / 共同 92 张）

只读 per_image.csv，不改任何权重与图像。
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO = Path(r"H:\YJJ\Yolo_RGBD\MultiYoloRGB")
RUNS = REPO / "runs"


def safe_float(text: str) -> float:
    """未命中的行 NME 是空字符串，当成 0 处理（后面只对命中帧取均值）。"""
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def load_wide(path: Path, prefix: str) -> tuple[dict[str, tuple[bool, float]], list[str]]:
    """宽表：按 prefix 精确取那一组列，返回 {stem: (是否命中, nme)}。"""
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    columns = list(rows[0].keys())
    matched_col = f"{prefix}_matched"
    nme_col = f"{prefix}_nme"
    if matched_col not in columns:
        raise KeyError(f"{path.name} 里没有 {matched_col}，可选："
                       f"{[c for c in columns if c.endswith('_matched')]}")
    out = {}
    for row in rows:
        out[row["image"]] = (row[matched_col] == "True", safe_float(row[nme_col]))
    return out, [matched_col, nme_col]


def table1() -> None:
    """反转实验：四个条件都命中的帧上重算 NME。"""
    base, _ = load_wide(RUNS / "test_all_4ch" / "per_image.csv", "yolo11n_rgbd_4ch")
    inv_cross, _ = load_wide(RUNS / "test_inv" / "on_original" / "per_image.csv",
                             "yolo11n_rgbd_4ch_inv")

    # on_inverted 里有 2 个模型（inv 与 4ch），要重新读成两张
    rows = list(csv.DictReader(open(RUNS / "test_inv" / "on_inverted" / "per_image.csv",
                                   encoding="utf-8-sig")))
    cols = list(rows[0].keys())
    models = sorted({c[: -len("_matched")] for c in cols if c.endswith("_matched")})
    per_model = {}
    for model in models:
        per_model[model] = {
            row["image"]: (row[f"{model}_matched"] == "True",
                           safe_float(row[f"{model}_nme"]))
            for row in rows
        }
    print("on_inverted 里的模型:", models)

    # 原模型 @ 反转深度 = 名字里不带 _inv 的那个
    fwd_name = next(m for m in models if not m.endswith("_inv"))
    inv_name = next(m for m in models if m.endswith("_inv"))

    conditions = {
        "原模型 @ 原始深度": base,
        "原模型 @ 反转深度": per_model[fwd_name],
        "反转训练模型 @ 反转深度": per_model[inv_name],
        "反转训练模型 @ 原始深度": inv_cross,
    }

    common = set(base)
    for table in conditions.values():
        common &= {stem for stem, (ok, _n) in table.items() if ok}
    common = sorted(common)
    print(f"\n表1 四条件共同命中：{len(common)} 张")

    lines = ["condition,common_frames,nme_common,hits_full"]
    for name, table in conditions.items():
        values = [table[stem][1] for stem in common if stem in table]
        hits_full = sum(1 for ok, _n in table.values() if ok)
        nme = float(np.mean(values))
        print(f"  {name:24s} 共同帧均值 {nme:.6f}   全量命中 {hits_full}")
        lines.append(f"{name},{len(values)},{nme:.10f},{hits_full}")

    out = RUNS / "test_inv" / "same_frames_summary.csv"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已保存 {out.relative_to(REPO)}")


def table2() -> None:
    """置零重训：四个条件的共同命中帧上重算 NME。"""
    rows = list(csv.DictReader(open(RUNS / "test_w4zero_model" / "per_image.csv",
                                    encoding="utf-8-sig")))
    conditions: dict[str, dict[str, tuple[bool, float]]] = {}
    for row in rows:
        conditions.setdefault(row["condition"], {})[row["image"]] = (
            row["matched"] == "True", safe_float(row["nme"]))

    print("\n表2 条件:", list(conditions))
    common = set.intersection(*[set(t) for t in conditions.values()])
    for key, table in conditions.items():
        common &= {stem for stem, (ok, _n) in table.items() if ok}
    common = sorted(common)
    print(f"表2 四条件共同命中：{len(common)} 张")

    lines = ["condition,common_frames,nme_common,hits_full"]
    for name, table in conditions.items():
        values = [table[stem][1] for stem in common if stem in table]
        hits_full = sum(1 for ok, _n in table.values() if ok)
        nme = float(np.mean(values))
        print(f"  {name:16s} 共同帧均值 {nme:.6f}   全量命中 {hits_full}")
        lines.append(f"{name},{len(values)},{nme:.10f},{hits_full}")

    # 原模型在"置零重训真实深度命中"的那些帧上
    base_table = conditions["baseline"]
    base_hits = [stem for stem, (ok, _n) in base_table.items() if ok]
    orig_rows = list(csv.DictReader(open(RUNS / "test_all_4ch" / "per_image.csv",
                                         encoding="utf-8-sig")))
    orig = {r["image"]: (r["yolo11n_rgbd_4ch_matched"] == "True",
                         float(r["yolo11n_rgbd_4ch_nme"])) for r in orig_rows}
    on_base_hits = [orig[stem][1] for stem in base_hits if stem in orig]
    print(f"\n  原模型在置零重训命中的 {len(base_hits)} 张上：{np.mean(on_base_hits):.6f}")
    lines.append(f"原模型_在baseline命中帧上,{len(on_base_hits)},"
                 f"{np.mean(on_base_hits):.10f},100")

    out = RUNS / "test_w4zero_model" / "same_frames_summary.csv"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已保存 {out.relative_to(REPO)}")


if __name__ == "__main__":
    table1()
    table2()
