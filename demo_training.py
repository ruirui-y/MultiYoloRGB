# -*- coding: utf-8 -*-
"""三个最小实验，把「训练」拆到一眼能看懂。

每个实验只回答一个问题：
  实验 1  训练到底在干什么          → 挪一个数，让误差变小
  实验 2  为什么起点会改变最终结果  → 地形有两个坑，起点决定掉进哪个
  实验 3  为什么不能全部填同一个数  → 两个工位起点相同就永远相同

不依赖任何库，直接跑：
    .venv/Scripts/python.exe demo_training.py
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")

LINE = "=" * 68


# ------------------------------------------------------------------ 实验 1
def exp1():
    print(LINE)
    print("实验 1   训练到底在干什么")
    print(LINE)
    print("数据：三组，真答案是 y = 3x")
    print("      x=1 → y=3     x=2 → y=6     x=3 → y=9")
    print()
    print("模型：只有一个数 w，预测 = w × x")
    print("误差：预测和真答案差多少，平方后取平均")
    print()
    data = [(1.0, 3.0), (2.0, 6.0), (3.0, 9.0)]
    w, lr = 0.0, 0.05
    print("  轮次         w           误差")
    print("  " + "-" * 32)
    for i in range(11):
        loss = sum((w * x - y) ** 2 for x, y in data) / len(data)
        print("   %2d    %9.4f    %10.5f" % (i, w, loss))
        # 误差对 w 求导，往让误差变小的方向挪一小步
        grad = sum(2 * (w * x - y) * x for x, y in data) / len(data)
        w -= lr * grad
    print("  " + "-" * 32)
    print("  w 从 0 挪到接近 3，误差从 27 掉到接近 0。")
    print("  这就是「训练」的全部：算误差 → 往小的方向挪 → 再算 → 再挪。")
    print()


# ------------------------------------------------------------------ 实验 2
def exp2():
    print(LINE)
    print("实验 2   为什么起点（seed）会改变最终结果")
    print(LINE)
    print("实验 1 那道题只有一个正确答案，起点放哪都走到 3。")
    print("真实模型是 350 万个旋钮，地形像一片山脉，有无数个坑。")
    print("下面用一个只有两个坑的小例子：误差 = (w² − 1)²")
    print("  w = +1 和 w = −1 都在坑底（误差都是 0），但它们是两个不同的答案。")
    print()
    print("  起点       终点        终点误差")
    print("  " + "-" * 32)
    for start in (0.1, 0.5, 0.9, -0.1, -0.5, -0.9):
        w = start
        for _ in range(200):
            grad = 4 * w * (w * w - 1)          # 误差对 w 求导
            w -= 0.05 * grad
        loss = (w * w - 1) ** 2
        print("  %+5.2f    %+8.4f     %10.6f" % (start, w, loss))
    print("  " + "-" * 32)
    print("  起点 +0.1 → 掉进 +1 那个坑；起点 −0.1 → 掉进 −1 那个坑。")
    print("  两个终点误差都是 0，都是「最优解」，却是两个完全不同的模型。")
    print("  换成 350 万维：不同起点掉进不同坑，每个坑的定位误差不一样。")
    print("  三个 seed 差 43.9%，就是这么来的 —— 不是谁学得更久，是掉进了不同的坑。")
    print()


# ------------------------------------------------------------------ 实验 3
def exp3():
    print(LINE)
    print("实验 3   为什么不能全部填同一个数（全填 0 的问题）")
    print(LINE)
    print("同一层里有一批「长得一样」的工位。它们初始值如果完全相同，")
    print("电脑算出来的挪动指令也完全相同 → 挪完还是一样 → 永远一样。")
    print()
    print("  两个工位，各自看一眼输入（x 可以是负数）：")
    print("      h1 = max(0, w1 × x)       h2 = max(0, w2 × x)")
    print("      预测 = v1×h1 + v2×h2")
    print()
    print("  要学的目标：x 为正时答案 3x，x 为负时答案 −1x")
    print("      → 必须一个工位管正数、另一个管负数，才拟合得出来")
    print()

    data = [(0.5, 1.5), (1.0, 3.0), (2.0, 6.0),
            (-0.5, 0.5), (-1.0, 1.0), (-2.0, 2.0)]

    def train(w1, w2, lr=0.01, steps=4000):
        v1, v2 = 0.5, 0.5
        for _ in range(steps):
            g1 = g2 = gv1 = gv2 = 0.0
            for x, y in data:
                h1 = max(0.0, w1 * x)
                h2 = max(0.0, w2 * x)
                err = (v1 * h1 + v2 * h2) - y
                gv1 += 2 * err * h1
                gv2 += 2 * err * h2
                # 只有这一路没被 max(0,·) 截断，才有梯度传回去
                if h1 > 0:
                    g1 += 2 * err * v1 * x
                if h2 > 0:
                    g2 += 2 * err * v2 * x
            n = len(data)
            w1 -= lr * g1 / n
            w2 -= lr * g2 / n
            v1 -= lr * gv1 / n
            v2 -= lr * gv2 / n
        loss = sum(((v1 * max(0.0, w1 * x) + v2 * max(0.0, w2 * x)) - y) ** 2
                   for x, y in data) / len(data)
        return w1, w2, loss

    a1, a2, la = train(0.5, 0.5)
    b1, b2, lb = train(0.5, -0.5)
    print("  起点相同（两个都是 0.5）：")
    print("      w1 = %+9.6f      w2 = %+9.6f      误差 = %.6f" % (a1, a2, la))
    print("      → 2000 轮之后两个数还是「一模一样」，等于只有 1 个工位")
    print("      → 它只能管一个方向，另一半数据怎么都拟合不上，误差卡在 %.4f 下不来" % la)
    print()
    print("  起点不同（0.5 和 −0.5）：")
    print("      w1 = %+9.6f      w2 = %+9.6f      误差 = %.6f" % (b1, b2, lb))
    print("      → 一个往正数方向长、一个往负数方向长，分工完成")
    print("      → 误差直接降到 %.6f（几乎归零）" % lb)
    print()
    print("  所以初始值必须「各不相同」，靠的就是随机数。")
    print("  seed 就是这个随机数的编号：换个 seed，换一批起点。")
    print()


if __name__ == "__main__":
    exp1()
    exp2()
    exp3()
