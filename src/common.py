import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import os

np.random.seed(42)

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def plot_slln(samples, true_mean, title, save_path):
    cum_mean = np.cumsum(samples) / np.arange(1, len(samples) + 1)
    plt.figure()
    plt.plot(cum_mean, label="Cumulative Mean")
    if true_mean is not None:
        plt.axhline(true_mean, linestyle="--", label="Theoretical Mean")
    plt.xlabel("n")
    plt.ylabel("Cumulative Mean")
    plt.legend()
    plt.title(title)
    plt.savefig(save_path)
    plt.close()

def plot_clt(data, title, hist_path, qq_path):
    plt.figure()
    plt.hist(data, bins=40, density=True)
    plt.title(title)
    plt.savefig(hist_path)
    plt.close()

    plt.figure()
    stats.probplot(data, dist="norm", plot=plt)
    plt.title(title + " - Q-Q Plot")
    plt.savefig(qq_path)
    plt.close()
