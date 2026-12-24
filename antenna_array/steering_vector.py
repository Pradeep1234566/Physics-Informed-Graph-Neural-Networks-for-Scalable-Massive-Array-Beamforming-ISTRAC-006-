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