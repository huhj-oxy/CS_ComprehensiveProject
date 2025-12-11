import os

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


def ReadOutput(save, output_dir, show):
    save_name = 'test1_compiled_noNorm'

    # Load data from simulation
    data = np.load(f'{output_dir}/test1_0.npz', mmap_mode='r')
    T = data['T']
    size = data['size']

    # Initialize values
    total_s = np.zeros(T)
    total_i = np.zeros(T)
    total_r = np.zeros(T)

    s_runs = []
    i_runs = []
    r_runs = []

    run = 0

    pbar = tqdm(total=100, desc="Processing Data      ")

    while os.path.exists(f'{output_dir}/test1_{run}.npz'):
        data = np.load(f'{output_dir}/test1_{run}.npz', mmap_mode='r')
        logs = data['logs']
        T = data['T']
        size = data['size']

        susceptible = []
        infected = []
        removed = []

        for t in range(T):
            s = 0
            i = 0
            r = 0
            for index in range(len(logs)):
                if logs[index][t][4] == 0:
                    s += 1
                elif logs[index][t][4] == 1:
                    i += 1
                elif logs[index][t][4] == 2:
                    r += 1
            susceptible.append(s)
            infected.append(i)
            removed.append(r)

        susceptible = np.array(susceptible)
        infected = np.array(infected)
        removed = np.array(removed)

        s_runs.append(susceptible)
        i_runs.append(infected)
        r_runs.append(removed)

        total_s += susceptible
        total_i += infected
        total_r += removed

        pbar.update(1)
        run += 1

    total_s /= (run * size)
    total_i /= (run * size)
    total_r /= (run * size)

    time = np.arange(0, T, 1)
    # max_t = np.argmax(total_i)
    # time = time / max_t

    if show:
        fig2 = plt.figure()
        ax2 = fig2.add_subplot(1, 1, 1)

        ax2.plot(time, total_s, color='dodgerblue')
        ax2.plot(time, total_i, color='crimson')
        ax2.plot(time, total_r, color='forestgreen')

        s_runs = np.array(s_runs) / size
        i_runs = np.array(i_runs) / size
        r_runs = np.array(r_runs) / size

        for r in range(run):
            ax2.plot(time, s_runs[r], color='dodgerblue', alpha=0.05)
            ax2.plot(time, i_runs[r], color='crimson', alpha=0.05)
            ax2.plot(time, r_runs[r], color='forestgreen', alpha=0.05)

        plt.show()

    if save:
        np.savez_compressed(
            f"{output_dir}/{save_name}.npz",
            total_s=total_s, total_i=total_i, total_r=total_r, runs=run, T=T
        )


