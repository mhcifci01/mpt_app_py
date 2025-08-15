import matplotlib.pyplot as plt
import numpy as np

def plot_efficient_frontier(rets, vols, show=True):
    plt.figure()
    plt.plot(vols, rets, marker='o', linestyle='-')
    plt.xlabel('Volatility (σ)')
    plt.ylabel('Return (μ)')
    plt.title('Efficient Frontier')
    if show:
        plt.show()

def scatter_portfolios(vols, rets, labels=None, show=True):
    plt.figure()
    plt.scatter(vols, rets)
    if labels is not None:
        for i, txt in enumerate(labels):
            plt.annotate(txt, (vols[i], rets[i]))
    plt.xlabel('Volatility (σ)')
    plt.ylabel('Return (μ)')
    plt.title('Portfolios')
    if show:
        plt.show()
