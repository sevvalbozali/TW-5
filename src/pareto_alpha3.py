import numpy as np
from common import plot_slln, plot_clt, ensure_dir

# ---------- Paths ----------
slln_path = "results/pareto_alpha3/slln"
clt_path = "results/pareto_alpha3/clt"

ensure_dir(slln_path)
ensure_dir(clt_path)

# Pareto parameters
alpha = 3
xm = 1

# ---------- SLLN ----------
n = 10000
samples = (np.random.pareto(alpha, n) + 1) * xm

plot_slln(
    samples,
    true_mean=alpha * xm / (alpha - 1),  # 1.5
    title="SLLN - Pareto(α=3)",
    save_path=f"{slln_path}/slln_pareto_alpha3.png"
)

# ---------- CLT ----------
m = 1000
n_values = [2, 5, 10, 30, 50, 100]

var = alpha * xm**2 / ((alpha - 1)**2 * (alpha - 2))  # 0.75
mean = alpha * xm / (alpha - 1)

for n in n_values:
    sample_means = []

    for _ in range(m):
        x = (np.random.pareto(alpha, n) + 1) * xm
        sample_means.append(np.mean(x))

    standardized = np.sqrt(n) * (np.array(sample_means) - mean) / np.sqrt(var)

    plot_clt(
        standardized,
        title=f"CLT - Pareto(α=3), n={n}",
        hist_path=f"{clt_path}/hist_n{n}.png",
        qq_path=f"{clt_path}/qq_n{n}.png"
    )
