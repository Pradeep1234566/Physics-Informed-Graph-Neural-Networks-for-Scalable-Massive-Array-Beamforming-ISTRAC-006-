"""
This module generates the steering vector of a Uniform Linear
Array (ULA) for a specified number of antenna elements and
inter-element phase difference. The first antenna is considered
the reference element. The cumulative phase shift experienced
by each antenna is calculated using its spatial index and
converted into a complex exponential coefficient using Euler's
formula. The resulting steering vector represents the relative
phase response of the antenna array towards an incoming signal.
"""

import numpy as np


def steering_vector(num_antennas, phase_difference):

    # Generate antenna indices
    antenna_index = np.arange(num_antennas)

    # Calculate cumulative phase shifts
    phase_shifts = antenna_index * phase_difference

    # Generate complex steering vector
    a = np.exp(1j * phase_shifts)

    return a


if __name__ == "__main__":

    num_antennas = 4

    phase_difference = np.pi / 2

    a = steering_vector(
        num_antennas,
        phase_difference
    )

    print("Number of antennas:", num_antennas)

    print("\nSteering vector:")
    print(np.round(a, 4))

    print("\nMagnitude:")
    print(np.abs(a))

    print("\nPhase shifts in degrees:")
    print(np.round(np.angle(a, deg=True) % 360, 4))