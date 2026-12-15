import csv
import numpy as np
import matplotlib.pyplot as plt

# 1. 读取实验数据
with open("robust_results.csv", "r") as f:
    rows = list(csv.DictReader(f))

methods = [
    "Clean L2",
    "Outlier L2",
    "Huber",
    "Cauchy"
]

colors = [
    "#607D8B",
    "#E57373",
    "#FFB74D",
    "#4CAF50"
]

clean_rms = [
    float(r["Clean_RMS"]) for r in rows
]

inlier_rms = [
    float(r["Inlier_RMS"]) for r in rows
]

rotation = [
    float(r["Rotation_Change_deg"]) for r in rows
]

translation = [
    float(r["Translation_Change"]) for r in rows
]

# 2. 通用柱状图函数
def draw_chart(values, title, ylabel, filename):

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        methods,
        values,
        color=colors,
        width=0.6
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4
    )

    ax.set_title(title, fontsize=15)
    ax.set_ylabel(ylabel)

    ax.set_ylim(0, max(values) * 1.2)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

    print("Saved:", filename)


# 3. 绘制原始未污染数据误差
draw_chart(
    clean_rms,
    "Reprojection Error on Clean Observations",
    "RMS Error (px)",
    "robust_clean_rms.png"
)

# 4. 绘制正常观测误差
draw_chart(
    inlier_rms,
    "Inlier Reprojection Error",
    "RMS Error (px)",
    "robust_inlier_rms.png"
)

# 5. 绘制旋转变化
draw_chart(
    rotation,
    "Rotation Deviation under Outliers",
    "Rotation Change (deg)",
    "robust_rotation.png"
)

# 6. 绘制平移变化
draw_chart(
    translation,
    "Translation Deviation under Outliers",
    "Translation Change (squares)",
    "robust_translation.png"
)

print("\nAll charts generated successfully!")
