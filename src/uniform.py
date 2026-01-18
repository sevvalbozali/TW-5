import numpy as np
from common import plot_slln, plot_clt, ensure_dir

# ---------- Paths ----------
slln_path = "results/uniform/slln"
clt_path = "results/uniform/clt"

ensure_dir(slln_path)
ensure_dir(clt_path)

# ---------- SLLN ----------
n = 10000
samples = np.random.uniform(0, 1, n)

plot_slln(
    samples,
    true_mean=0.5,
    title="SLLN - Uniform(0,1)",
    save_path=f"{slln_path}/slln_uniform.png"
)

# ---------- CLT ----------
m = 1000
n_values = [2, 5, 10, 30, 50, 100]

for n in n_values:
    sample_means = []

    for _ in range(m):
        x = np.random.uniform(0, 1, n)
        sample_means.append(np.mean(x))

    standardized = (
        np.sqrt(n)
        * (np.array(sample_means) - 0.5)
        / np.sqrt(1 / 12)
    )

    plot_clt(
        standardized,
        title=f"CLT - Uniform(0,1), n={n}",
        hist_path=f"{clt_path}/hist_n{n}.png",
        qq_path=f"{clt_path}/qq_n{n}.png"
    )
