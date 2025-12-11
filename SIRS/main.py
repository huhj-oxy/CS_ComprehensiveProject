import csv

import numpy as np

import SIRS
import ReadOutput
import PredictModel

# Save Files? Output Directory
save = True
file_dir = '../simulation/resusCoef'
file = 'resusCoef_0200'

runSim = False
predict = True
showPlot = False

# Number of Runs
start = 0
run = 100

# File Number
file_start = 1
file_end = 20

# = = = = = = = = = = = = = = = = = = = #
# - - - - Simulation Parameters - - - - #
# = = = = = = = = = = = = = = = = = = = #

# Number of Frames and Time Step
T = 10000
dt = 0.01

# Random Movement Parameters
speed_limit = 0.20
accelerator = 0.10

# Population Size, Initialization
size = 100
infected = 10
removed = 0

# Infection Parameters
infect_dist = 0.010
infect_func = '*'

# Removal Parameters
remove_coef = 0.001
resusc_coef = 0.0200

# Display Settings: Shows individual run
show_plot = False
# Animation Setting
show_animation = False

# = = = = = = = = = = = = = = = = = = = #
# - - - - Prediction Parameters - - - - #
# = = = = = = = = = = = = = = = = = = = #

# Predict Range (beta)
b_min = 0.20
b_max = 0.30
db = 1.0 * 10**(-2)

# Predict Range (gamma)
g_min = 0.05
g_max = 0.15
dg = 1.0 * 10**(-2)

# Predict Range (zeta)
z_min = 2.20
z_max = 2.40
dz = 1.0 * 10**(-2)

b_param = [b_min, b_max, db]
g_param = [g_min, g_max, dg]
z_param = [z_min, z_max, dz]

result = []


# = = = = = = = = = = = = = = = = = = = = #
# - - - - - - Predict Helper  - - - - - - #
# = = = = = = = = = = = = = = = = = = = = #
def predict3var_helper(b_range, g_range, z_range):
    value = []
    b_find = True
    g_find = True
    z_find = True

    while b_find or g_find or z_find:
        b_find = True
        g_find = True
        z_find = True

        value = PredictModel.PredictModel3var(b_range, g_range, z_range, predict_file)

        value[0] = round(value[0], 2)
        value[1] = round(value[1], 2)
        value[2] = round(value[2], 2)

        np.round(b_range, 2)
        np.round(g_range, 2)
        np.round(z_range, 2)

        # b Finds outside of given range?
        if round(value[0] + b_range[2], 2) >= round(b_range[1], 2):
            b_range[0] = b_range[1] - 2 * b_range[2]
            b_range[1] = b_range[1] + 10 * b_range[2]

        elif round(value[0], 2) == round(b_range[0], 2):
            b_range[1] = b_range[0] + 2 * b_range[2]
            b_range[0] = b_range[0] - 10 * b_range[2]
            if b_range[0] < 0:
                b_range[0] = 0

        else:
            b_find = False

        # g Finds outside of given range?
        if round(value[1] + g_range[2], 2) >= round(g_range[1], 2):
            g_range[0] = g_range[1] - 2 * g_range[2]
            g_range[1] = g_range[1] + 10 * g_range[2]

        elif round(value[1], 2) == round(g_range[0], 2):
            g_range[1] = g_range[0] + 2 * g_range[2]
            g_range[0] = g_range[0] - 10 * g_range[2]
            if g_range[0] < 0:
                g_range[0] = 0

        else:
            g_find = False

        # z Finds outside of given range?
        if round(value[2] + z_range[2], 2) >= round(z_range[1], 2):
            z_range[0] = z_range[1] - 2 * z_range[2]
            z_range[1] = z_range[1] + 10 * z_range[2]
        
        elif value[2] == 0 and z_range[0] == 0:
            z_find = False
        
        elif round(value[2], 2) == round(z_range[0], 2):
            z_range[1] = z_range[0] + 2 * z_range[2]
            z_range[0] = z_range[0] - 10 * z_range[2]
            if z_range[0] < 0:
                z_range[0] = 0

        else:
            z_find = False

        b_range = np.round(b_range, 2)
        g_range = np.round(g_range, 2)
        z_range = np.round(z_range, 2)

        # print(b_range, g_range, z_range)

    # Readjust b range based on value found
    if value[0] - 5 * b_range[2] > b_range[0]:
        b_range[0] = value[0] - 5 * b_range[2]
    if value[0] + 5 * b_range[2] < b_range[1]:
        b_range[1] = value[0] + 5 * b_range[2]

    # Readjust g range based on value found
    if value[1] - 5 * g_range[2] > g_range[0]:
        g_range[0] = value[1] - 5 * g_range[2]
    if value[1] + 5 * g_range[2] < g_range[1]:
        g_range[1] = value[1] + 5 * g_range[2]

    # Readjust z range based on value found
    if value[2] - 5 * z_range[2] > z_range[0]:
        z_range[0] = value[2] - 5 * z_range[2]
    if value[2] + 5 * z_range[2] < z_range[1]:
        z_range[1] = value[2] + 5 * z_range[2]

    b_range = np.round(b_range, 2)
    g_range = np.round(g_range, 2)
    z_range = np.round(z_range, 2)

    return [value, b_range, g_range, z_range]


# = = = = = = = = = = = = = = = = = = = = #
# - - - - - - Run Simulations - - - - - - #
# = = = = = = = = = = = = = = = = = = = = #

for i in range(file_start, file_end + 1, 1):
    output_dir = f'{file_dir}/{file}/{file}_{i}'
    predict_file = output_dir + '/test1_compiled_noNorm.npz'

    # Run Simulation
    if runSim:
        SIRS.SIRS(output_dir, save, run, T, dt, speed_limit, accelerator, size, infected, removed,
                  infect_dist, infect_func, remove_coef, resusc_coef, show_plot, show_animation)
        ReadOutput.ReadOutput(save, output_dir, showPlot)
    
    # print(i)
    # Predict Parameters
    if predict:
        pred = predict3var_helper(b_param, g_param, z_param)
        result.append(pred[0])
        b_param = pred[1]
        g_param = pred[2]
        z_param = pred[3]


# = = = = = = = = = = = = = = = = = = = = #
# - - - - - - - Write Files - - - - - - - #
# = = = = = = = = = = = = = = = = = = = = #

# Output File Directory
write_dir = f'{file_dir}/result.txt'

if predict:
    data = []
    for i in range(0, file_end - file_start + 1):
        data.append([T, dt, speed_limit, accelerator, size, infected, removed,
                     infect_dist, infect_func, remove_coef, resusc_coef, result[i][0], result[i][1], result[i][2], result[i][3]])

    with open(write_dir, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(data)

print(np.array(result))

