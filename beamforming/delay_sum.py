"""
This module implements conventional Delay-and-Sum (DAS)
beamforming for a Uniform Linear Array (ULA). The received
signals experience different phase shifts depending on the
angle of arrival of the incoming signal. The complex conjugate
of the steering vector is used to compensate for these phase
differences, enabling constructive combination of the desired
signal. The output is normalized by the number of antenna
elements to maintain unit gain in the desired direction.
This algorithm serves as a conventional baseline for evaluating
adaptive beamforming and physics-informed Graph Neural Networks.
"""

import numpy as np


def delay_sum(X, a):

    # Determine number of antenna elements
    num_antennas = len(a)

    # Verify dimensions
    if X.shape[0] != num_antennas:
        raise ValueError(
            "Antenna count and steering vector size must match"
        )

    # Calculate normalized beamforming weights
    w = a / num_antennas

    # Apply conjugate weights and combine signals
    y = np.conj(w) @ X

    return y, w


if __name__ == "__main__":

    # Example steering vector
    a = np.array([
        1,
        1j,
        -1,
        -1j
    ])

    # Example transmitted signal
    s = np.array([
        1 + 1j,
        1 - 1j,
        -1 + 1j,
        -1 - 1j
    ]) / np.sqrt(2)

    # Generate received signal matrix
    X = np.outer(a, s)

    # Perform Delay-and-Sum beamforming
    y, w = delay_sum(X, a)

    print("Beamforming weights:")
    print(np.round(w, 4))

    print("\nOriginal signal:")
    print(np.round(s, 4))

    print("\nRecovered signal:")
    print(np.round(y, 4))

    # Verify signal recovery
    if np.allclose(s, y):
        print("\nPASS: Signal recovered successfully")

    else:
        print("\nFAIL: Signal recovery unsuccessful")