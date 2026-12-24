"""
This module simulates the reception of a transmitted signal by
multiple antenna elements in a Uniform Linear Array (ULA).
The outer product of the steering vector and transmitted signal
is calculated to generate a two-dimensional received signal
matrix. Each row represents an individual antenna element,
while each column represents a particular symbol instant.
The resulting matrix captures the spatial phase differences
introduced by the incoming signal direction under an ideal
narrowband propagation model.
"""

import numpy as np


def received_signal(a, s):

    # Generate received signal matrix
    X = np.outer(a, s)

    return X


if __name__ == "__main__":

    # Example steering vector
    a = np.array([
        1,
        1j,
        -1,
        -1j
    ])

    # Example transmitted QPSK symbols
    s = np.array([
        1 + 1j,
        1 - 1j,
        -1 + 1j,
        -1 - 1j
    ]) / np.sqrt(2)

    X = received_signal(a, s)

    print("Received signal matrix:")

    print(np.round(X, 4))

    print("\nReceived signal shape:", X.shape)