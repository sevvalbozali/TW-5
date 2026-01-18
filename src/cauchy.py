import numpy as np
from common import plot_slln, plot_clt, ensure_dir

# ---------- Paths ----------
slln_path = "results/cauchy/slln"
clt_path = "results/cauchy/clt"

ensure_dir(slln_path)
ensure_dir(clt_path)

# ---------- SLLN ----------
n = 10000
samples = np.random.standard_cauchy(n)

plot_slln(
    samples,
    true_mean=None,  # mean does NOT exist
    title="SLLN - Cauchy(0,1)",
    save_path=f"{slln_path}/slln_cauchy.png"
)

# ---------- CLT ----------
m = 1000
n_values = [2, 5, 10, 30, 50, 100]

for n in n_values:
    sample_means = []

    for _ in range(m):
        x = np.random.standard_cauchy(n)
        sample_means.append(np.mean(x))

    # no standardization possible (mean & variance undefined)
    standardized = np.array(sample_means)

    plot_clt(
        standardized,
        title=f"CLT - Cauchy(0,1), n={n}",
        hist_path=f"{clt_path}/hist_n{n}.png",
        qq_path=f"{clt_path}/qq_n{n}.png"
    )
