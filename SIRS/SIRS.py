import os

import numpy as np
import matplotlib.pyplot as plt
import random
import math

from matplotlib.animation import FuncAnimation
import matplotlib.animation as animation
from tqdm import tqdm


def SIRS(output_dir, save, run, T, dt, speed_limit, accelerator, size, infected, removed,
        infect_dist, infect_func, remove_coef, resus_coef, show_plot, show_animation):

    save_name = 'test1'

    # Number of Runs
    start = 0

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    while os.path.exists(f'{output_dir}/{save_name}_{start}.npz'):
        start += 1

    def infect_function(dist, function):
        if function == 'g':
            return math.exp(-1 / 2 * (dist / infect_dist) ** 2)
        else:
            return 0

    def remove_function(time):
        return remove_coef

    def fshow_plot(log):
        susceptible = []
        infected = []
        removed = []

        for t in range(T):
            s = 0
            i = 0
            r = 0
            for index in range(len(log)):
                if log[index][t][4] == 0:
                    s += 1
                elif log[index][t][4] == 1:
                    i += 1
                elif log[index][t][4] == 2:
                    r += 1
            susceptible.append(s)
            infected.append(i)
            removed.append(r)

        susceptible = np.array(susceptible)
        infected = np.array(infected)
        removed = np.array(removed)

        time = np.arange(0, len(susceptible), 1)

        fig2 = plt.figure()
        ax2 = fig2.add_subplot(1, 1, 1)

        ax2.plot(time, susceptible)
        ax2.plot(time, infected)
        ax2.plot(time, removed)

    def fshow_animation(log):

        def animate(i):
            ax1.clear()
            for k in range(size):
                if log[k][i][4] == 0:
                    ax1.scatter(log[k][i][0], log[k][i][1], color='dodgerblue', marker='o')
                elif log[k][i][4] == 1:
                    ax1.scatter(log[k][i][0], log[k][i][1], color='crimson', marker='X')
                elif log[k][i][4] == 2:
                    ax1.scatter(log[k][i][0], log[k][i][1], color='forestgreen', marker='P')

            ax1.set_xlim((0.0, 1.0))
            ax1.set_ylim((0.0, 1.0))

        fig = plt.figure()
        ax1 = fig.add_subplot(1, 1, 1)

        ani = FuncAnimation(fig, animate, frames=T, interval=0.1, repeat=True)

        writer = animation.FFMpegWriter(fps=30, bitrate=1800)
        ani.save(f'{output_dir}/Random Motion.mp4', writer=writer)

        plt.show()

    class Person:
        def __init__(self, x, y, vx, vy, state):
            self.x = x
            self.y = y
            self.vx = vx
            self.vy = vy
            self.state = state
            self.time = 0
            self.log = []

        def update_pos(self):
            if self.x + self.vx * dt > 1 or self.x + self.vx * dt < 0:
                self.vx *= -1
            self.x += self.vx * dt

            if self.y + self.vy * dt > 1 or self.y + self.vy * dt < 0:
                self.vy *= -1
            self.y += self.vy * dt

            self.vx += (random.random() - 0.5) * accelerator
            self.vy += (random.random() - 0.5) * accelerator

            speed = math.sqrt(self.vx ** 2 + self.vy ** 2)

            if speed > speed_limit:
                self.vx = self.vx / speed * speed_limit
                self.vy = self.vy / speed * speed_limit

            self.log.append([self.x, self.y, self.vx, self.vy, self.state])

            self.time += dt

        def log_info(self):
            return [self.x, self.y, self.state]

        def get_x(self):
            return self.x

        def get_y(self):
            return self.y

        def get_state(self):
            return self.state

        def compare_x(self, other):
            return self.x - other.x

        def compare_y(self, other):
            return self.y - other.y

        def get_log(self):
            return self.log

        def get_time(self):
            return self.time

    class Population:
        def __init__(self, size, infected, removed):
            self.size = size
            self.arr = []
            self.infected = infected
            self.removed = removed

            pos = np.random.random((size, 2))
            vel = (np.random.random((size, 2)) - 0.5) * accelerator

            for i in range(size):
                if i < size - infected - removed:
                    self.arr.append(Person(pos[i][0], pos[i][1], vel[i][0], vel[i][1], 0))
                elif i < size - removed:
                    self.arr.append(Person(pos[i][0], pos[i][1], vel[i][0], vel[i][1], 1))
                else:
                    self.arr.append(Person(pos[i][0], pos[i][1], vel[i][0], vel[i][1], 2))

        # Sort in the order of x
        def sort_arr_x(self):
            self.arr.sort(key=lambda person: person.y)

        # Sort in the order of y
        def sort_arr_y(self):
            self.arr.sort(key=lambda person: person.x)

        # Updates position and state
        def update(self):
            for index in range(self.size):
                self.arr[index].update_pos()

            # Sort in x,
            self.sort_arr_x()

            # Compare all individuals
            for i in range(self.size):

                # If Infected,
                if self.arr[i].state == 1:
                    for j in range(self.size):

                        # Skip if already infected
                        if self.arr[j].state == 1 or self.arr[j].state == 2:
                            continue

                        x_dist = math.fabs(self.arr[i].compare_x(self.arr[j]))

                        # Only calculate if x distance is within the range
                        if x_dist < infect_dist:
                            y_dist = math.fabs(self.arr[i].compare_y(self.arr[j]))

                            # If within the infection radius,
                            dist = math.sqrt(x_dist ** 2 + y_dist ** 2)
                            if dist < infect_dist and random.random() < infect_function(dist, infect_func):
                                self.arr[j].state = 1
                                self.arr[j].time = 0

                    if random.random() < remove_function(self.arr[i].time):
                        self.arr[i].state = 2
                        self.arr[i].time = 0

                if self.arr[i].state == 2 and random.random() < resus_coef:
                    self.arr[i].state = 0
                    self.arr[i].time = 0

        def log(self):
            log = []
            for i in range(self.size):
                log.append(self.arr[i].get_log())
            return log

    for r in range(start, start + run, 1):
        population = Population(size, infected, removed)

        for t in range(T):
            population.update()

        if show_plot and run <= 5:
            fshow_plot(population.log())
        if show_animation:
            fshow_animation(population.log())

        if save:
            np.savez_compressed(
                f"{output_dir}/{save_name}_{r}.npz",
                logs=population.log(), T=T, dt=dt, size=size, infected=infected, removed=removed,
                infect_dist=infect_dist, remove_coef=remove_coef, run=run
            )

    if show_plot:
        plt.show()
