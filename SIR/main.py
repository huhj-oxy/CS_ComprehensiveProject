import csv

import numpy as np

import SIR
import ReadOutput
import PredictModel

# Save Files? Output Directory
save = True
file_dir = 'simulation/removeCoef'
file = 'removeCoef_100'

runSim = False
predict = True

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
infect_func = 'g'

# Removal Parameters
remove_coef = 0.100

# Display Settings: Shows individual run
show_plot = False
# Animation Setting
show_animation = False

# = = = = = = = = = = = = = = = = = = = #
# - - - - Prediction Parameters - - - - #
# = = = = = = = = = = = = = = = = = = = #

# Predict Range (beta)
b_min = 0.00
b_max = 1.00
db = 1.0 * 10**(-2)

# Predict Range (gamma)
g_min = 0.05
g_max = 0.15
dg = 1.0 * 10**(-2)

result = []

# = = = = = = = = = = = = = = = = = = = = #
# - - - - - - Run Simulations - - - - - - #
# = = = = = = = = = = = = = = = = = = = = #

for i in range(file_start, file_end + 1, 1):
    output_dir = f'{file_dir}/{file}/{file}_{i}'
    # output_dir = f'/Volumes/Haeil/[Occidental College]/[Computer Science Senior Comps]/infectDist/{file}/{file}_{i}'

    predict_file = output_dir + '/test1_compiled_noNorm.npz'

    # Run Simulation
    if runSim:
        SIR.SIR(output_dir, save, run, T, dt, speed_limit, accelerator, size, infected, removed,
                infect_dist, infect_func, remove_coef, show_plot, show_animation)
        ReadOutput.ReadOutput(save, output_dir)

    # Predict Parameters
    if predict:
        value = []
        b_find = True
        g_find = True

        while b_find or g_find:
            b_find = True
            g_find = True
            
            value = PredictModel.PredictModel(b_min, b_max, db, g_min, g_max, dg, predict_file)

            value[0] = round(value[0], 2)
            value[1] = round(value[1], 2)

            b_min = round(b_min, 2)
            b_max = round(b_max, 2)
            g_min = round(g_min, 2)
            g_max = round(g_max, 2)

            # print(value, b_min, b_max, db, g_min, g_max, dg)

            # b Finds outside of given range?
            if round(value[0] + db, 2) >= b_max:
                b_min = b_max - 2 * db
                b_max = b_max + 10 * db

            elif value[0] == b_min:
                b_max = b_min + 2 * db
                b_min = b_min - 10 * db
                if b_min < 0:
                    b_min = 0

            else:
                b_find = False

            # g Finds outside of given range?
            if round(value[1] + dg, 2) >= g_max:
                g_min = g_max - 2 * dg
                g_max = g_max + 10 * dg

            elif value[1] == g_min:
                g_max = g_min + 2 * dg
                g_min = g_min - 10 * dg
                if g_min < 0:
                    g_min = 0

            else:
                g_find = False

            # print(b_find, g_find)

        # print('\n', value[0], value[1], b_min, b_max, g_min, g_max)

        # Readjust b range based on value found
        if value[0] - 5 * db > b_min:
            b_min = value[0] - 5 * db
        if value[0] + 5 * db < b_max:
            b_max = value[0] + 5 * db

        # Readjust g range based on value found
        if value[1] - 5 * dg > g_min:
            g_min = value[1] - 5 * dg
        if value[1] + 5 * dg < g_max:
            g_max = value[1] + 5 * dg

        # print(value[0], value[1], b_min, b_max, g_min, g_max)

        result.append(value)

# Write to output file
write_dir = f'{file_dir}/result.txt'
if predict:
    data = []
    for i in range(0, file_end - file_start + 1):

        data.append([T, dt, speed_limit, accelerator, size, infected, removed,
                     infect_dist, infect_func, remove_coef, result[i][0], result[i][1], result[i][2]])

    with open(write_dir, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(data)

print(np.array(result))
