import numpy as np
from common import plot_slln, plot_clt, ensure_dir

# ---------- Paths ----------
slln_path = "results/pareto_alpha1_5/slln"
clt_path = "results/pareto_alpha1_5/clt"

ensure_dir(slln_path)
ensure_dir(clt_path)

# Pareto parameters
alpha = 1.5
xm = 1

# ---------- SLLN ----------
n = 10000
samples = (np.random.pareto(alpha, n) + 1) * xm

plot_slln(
    samples,
    true_mean=alpha * xm / (alpha - 1),  # mean exists (=3)
    title="SLLN - Pareto(α=1.5)",
    save_path=f"{slln_path}/slln_pareto_alpha1_5.png"
)

# ---------- CLT ----------
m = 1000
n_values = [2, 5, 10, 30, 50, 100]

mean = alpha * xm / (alpha - 1)  # 3

for n in n_values:
    sample_means = []

    for _ in range(m):
        x = (np.random.pareto(alpha, n) + 1) * xm
        sample_means.append(np.mean(x))

    # ⚠️ variance does NOT exist → no proper standardization
    standardized = np.sqrt(n) * (np.array(sample_means) - mean)

    plot_clt(
        standardized,
        title=f"CLT - Pareto(α=1.5), n={n}",
        hist_path=f"{clt_path}/hist_n{n}.png",
        qq_path=f"{clt_path}/qq_n{n}.png"
    )
