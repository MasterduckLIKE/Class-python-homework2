"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
import matplotlib.pyplot as plt
# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # 预测区域：用离散色图区分三类
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5],
                colors=["#f4a6a6", "#a6c8f4", "#a6f4b8"], alpha=0.35)

    # 真实样本点：按真实类别着色
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap="viridis",
                         edgecolor="k", s=25)

    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("Decision regions")

# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    n_classes = len(class_names)

    for i, ax in enumerate(axes):
        # 修正：main.py 传进来的形状是 (120, 160, 3)，直接取最后维度的第 i 类
        prob = probabilities[:, :, i]

        im = ax.contourf(xx, yy, prob, levels=np.linspace(0, 1, 11),
                         cmap="viridis", vmin=0, vmax=1)
        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")
        ax.set_title(f"P({class_names[i]})")
        cbar = ax.figure.colorbar(im, ax=ax)
        cbar.set_label("Probability")

# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # 真实样本点
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap="coolwarm",
               edgecolor="k", s=20)

    # 取 x2, x3 的网格，解 w0*x2 + w1*x3 + w2*x4 + b = 0 得到 x4
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 20)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 20)
    X2, X3 = np.meshgrid(x2, x3)

    coef = model.coef_[0]
    intercept = model.intercept_[0]
    # coef 对应 [x2, x3, x4]
    X4 = -(coef[0] * X2 + coef[1] * X3 + intercept) / coef[2]

    ax.plot_surface(X2, X3, X4, alpha=0.4, color="gray")

    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("P(virginica) = 0.5 boundary")

# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # 构造 3D 探针网格
    n = 12
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), n)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), n)
    x4 = np.linspace(X[:, 2].min(), X[:, 2].max(), n)
    X2, X3, X4 = np.meshgrid(x2, x3, x4)
    grid = np.c_[X2.ravel(), X3.ravel(), X4.ravel()]

    # 二分类模型 classes_ = [1, 2]，第二列是 P(virginica)
    prob = model.predict_proba(grid)[:, 1]

    sc = ax.scatter(X2.ravel(), X3.ravel(), X4.ravel(), c=prob,
                    cmap="viridis", vmin=0, vmax=1, s=8, alpha=0.35)

    # 真实点叠加
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap="coolwarm",
               edgecolor="k", s=20)

    cbar = ax.figure.colorbar(sc, ax=ax, shrink=0.6)
    cbar.set_label("P(virginica)")

    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("Probability in 3D feature space")

# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")
