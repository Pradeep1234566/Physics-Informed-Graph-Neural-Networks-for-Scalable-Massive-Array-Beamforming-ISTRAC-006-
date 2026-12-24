"""
This module generates the steering vector of a Uniform Linear Array (ULA)
for a given number of antenna elements and inter-element phase difference.
The first antenna is considered the reference element, and the cumulative
phase shift of each subsequent antenna is calculated using its spatial
index. These phase shifts are converted into complex exponential
coefficients using Euler's formula. The resulting steering vector
represents the relative phase response of the antenna array to a signal
arriving from a particular direction. It is a fundamental component of
antenna array modelling, directional signal reception and beamforming.
"""


import numpy as np


def steering_vector(num_antennas, phase_difference):

    antenna_index = np.arange(num_antennas)

    phase_shifts = antenna_index * phase_difference

    a = np.exp(1j * phase_shifts)

    return a


if __name__ == "__main__":

    a = steering_vector(4, np.pi / 2)

    print("Steering vector:")

    print(np.round(a, 4))