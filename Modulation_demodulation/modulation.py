"""
This module generates the transmitted communication signal using Quadrature
Phase Shift Keying (QPSK) modulation. A random binary sequence is generated
and grouped into pairs of two bits, where each pair represents a single
QPSK symbol. The binary values are converted into bipolar In-phase (I)
and Quadrature (Q) components and combined to form complex baseband
symbols. The resulting signal is normalized by sqrt(2) to maintain unit
average symbol energy. This signal represents the desired information
transmitted by the satellite and serves as the input to the antenna
array simulation.
"""


import numpy as np


def qpsk_modulation(N=10000):

    if N % 2 != 0:
        raise ValueError("Number of bits must be even")

    bits = np.random.randint(0, 2, N)

    bit_pairs = bits.reshape(-1, 2)

    I = 2 * bit_pairs[:, 0] - 1
    Q = 2 * bit_pairs[:, 1] - 1

    s = (I + 1j * Q) / np.sqrt(2)

    return bits, s


if __name__ == "__main__":

    np.random.seed(42)

    bits, s = qpsk_modulation()

    print("First 10 symbols:", s[:10])

    print("Signal shape:", s.shape)

    print("Signal power:", np.mean(np.abs(s)**2))