import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


# Numerical Method, returns array given beta, gamma, dt
def predict3var(beta, gamma, zeta, T, s_0, i_0, r_0, dt):
    # Initial S, I, R values
    s = [s_0]
    i = [i_0]
    r = [r_0]

    # Numerical steps for T-1 steps = Total of T steps including initial values
    for t in range(T - 1):
        s.append(s[t] + (zeta * r[t] - beta * s[t] * i[t]) * dt)
        i.append(i[t] + (beta * s[t] * i[t] - gamma * i[t]) * dt)
        r.append(r[t] + (gamma * i[t] - zeta * r[t]) * dt)

    return s, i, r


def PredictModel3var(b_param, g_param, z_param, read_dir):
    # Parameter Bounds
    b_min = b_param[0]
    b_max = b_param[1]
    db = b_param[2]

    g_min = g_param[0]
    g_max = g_param[1]
    dg = g_param[2]

    z_min = z_param[0]
    z_max = z_param[1]
    dz = z_param[2]

    # Load Data
    data = np.load(read_dir, mmap_mode='r')
    T = data['T']
    total_s = data['total_s']
    total_i = data['total_i']
    total_r = data['total_r']

    b_arr = np.arange(b_min, b_max, db)
    g_arr = np.arange(g_min, g_max, dg)
    z_arr = np.arange(z_min, z_max, dz)

    beta = 0
    gamma = 0
    zeta = 0
    mse = 100

    for b in tqdm(b_arr):
        dt = 0.01
        for g in g_arr:
            for z in z_arr:
                pred_s, pred_i, pred_r = predict3var(b, g, z, T, total_s[0], total_i[0], total_r[0], dt)
                new_mse = np.mean((total_s - pred_s)**2) + np.mean((total_i - pred_i)**2) + np.mean((total_r - pred_r)**2)

                if new_mse < mse:
                    mse = new_mse
                    beta = b
                    gamma = g
                    zeta = z

    return [beta, gamma, zeta, mse]


def predict2var(beta, gamma, T, s_0, i_0, r_0, dt):
    # Initial S, I, R values
    s = [s_0]
    i = [i_0]
    r = [r_0]

    # Numerical steps for T-1 steps = Total of T steps including initial values
    for t in range(T - 1):
        s.append(s[t] - beta * s[t] * i[t] * dt)
        i.append(i[t] + beta * s[t] * i[t] * dt - gamma * i[t] * dt)
        r.append(r[t] + gamma * i[t] * dt)

    return s, i, r


def PredictModel2var(b_param, g_param, read_dir):
    # Parameter Bounds
    b_min = b_param[0]
    b_max = b_param[1]
    db = b_param[2]

    g_min = g_param[0]
    g_max = g_param[1]
    dg = g_param[2]

    # Load Data
    data = np.load(read_dir, mmap_mode='r')
    T = data['T']
    total_s = data['total_s']
    total_i = data['total_i']
    total_r = data['total_r']

    b_arr = np.arange(b_min, b_max, db)
    g_arr = np.arange(g_min, g_max, dg)

    beta = 0
    gamma = 0
    mse = 100

    for b in tqdm(b_arr, desc="Predicting Parameters"):
        dt = 0.01
        for g in g_arr:
            pred_s, pred_i, pred_r = predict2var(b, g, T, total_s[0], total_i[0], total_r[0], dt)
            new_mse = np.mean((total_s - pred_s) ** 2) + np.mean((total_i - pred_i) ** 2) + np.mean(
                (total_r - pred_r) ** 2)

            if new_mse < mse:
                mse = new_mse
                beta = b
                gamma = g

    return [beta, gamma, mse]

def showPlot(beta, gamma, zeta, file_name):
    data = np.load(file_name, mmap_mode='r')
    T = data['T']
    s_0 = data['s_0']
    i_0 = data['i_0']
    r_0 = data['r_0']
    dt = data['dt']
    param = predict3var(beta, gamma, zeta, T, s_0, i_0, r_0, dt)