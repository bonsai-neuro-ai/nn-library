"""Visualize Van Hateren images through the retina front end, and how the LCN epsilon affects
output statistics.
"""

import matplotlib.pyplot as plt
import numpy as np

from nn_lib.datasets import VanHateren
from nn_lib.models.retina import Retina

if __name__ == "__main__":
    dataset = VanHateren("/data/datasets/vanhateren", mode="imc")
    idx = np.random.randint(len(dataset))
    native = dataset[idx]

    retina = Retina(px_per_degree=30, crop_border=0)
    plt.subplot(2, 2, 1)
    plt.imshow(retina(native, dataset.px_per_degree)[100:200, 100:200], cmap="gray", vmin=0, vmax=1)
    plt.axis("off")

    for i, window in enumerate([1, 4, 16]):
        retina.window = window
        plt.subplot(2, 2, i + 2)
        plt.imshow(
            retina(native, dataset.px_per_degree)[100:200, 100:200], cmap="gray", vmin=-3, vmax=3
        )
        plt.axis("off")

    plt.show()

    retina = Retina(px_per_degree=30, local_contrast_window=8, clip=(-3, 3), crop_border=32)
    n_images_statistics = 25
    epsilons = np.logspace(-5, 0, 6)
    quantiles = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    statistics = np.zeros((len(epsilons), len(quantiles) + 2))
    for i, eps in enumerate(epsilons):
        retina.zscore_epsilon = eps
        px_values = []
        for j in range(n_images_statistics):
            img = retina(dataset[j], dataset.px_per_degree)
            px_values.append(img.flatten()[::10])
            statistics[i, -2] = min(statistics[i, -2], np.min(img.flatten()))
            statistics[i, -1] = max(statistics[i, -1], np.max(img.flatten()))
        px_values = np.concatenate(px_values)
        statistics[i, :-2] = np.quantile(px_values, quantiles)

    plt.figure()
    plt.plot(epsilons, statistics, marker=".")
    plt.xscale("log")
    plt.xlabel("epsilon")
    plt.ylabel("px value")
    plt.legend([rf"{q} quantile" for q in quantiles] + ["min", "max"])
    plt.show()
