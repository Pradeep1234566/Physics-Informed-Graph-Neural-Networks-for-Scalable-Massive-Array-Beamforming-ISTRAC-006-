"""
This module performs QPSK demodulation and Bit Error Rate (BER)
calculation. The original binary information is recovered by
examining the signs of the real and imaginary components of the
received complex symbols. The recovered binary sequence is compared
with the originally transmitted sequence to evaluate the reliability
of the communication system and the performance of beamforming
algorithms.
"""

import numpy as np


def qpsk_demodulation(s):

    # Initialize recovered binary sequence
    received_bits = np.zeros(2 * len(s), dtype=int)

    # Recover In-phase bits
    received_bits[0::2] = (s.real > 0).astype(int)

    # Recover Quadrature bits
    received_bits[1::2] = (s.imag > 0).astype(int)

    return received_bits


def calculate_ber(bits, received_bits):

    if len(bits) != len(received_bits):
        raise ValueError("Bit sequence lengths must match")

    # Calculate number of incorrectly received bits
    errors = np.sum(bits != received_bits)

    # Calculate Bit Error Rate
    ber = errors / len(bits)

    return ber


if __name__ == "__main__":

    # Example QPSK symbols
    s = np.array([
        1 + 1j,
        1 - 1j,
        -1 + 1j,
        -1 - 1j
    ]) / np.sqrt(2)

    original_bits = np.array([
        1, 1, 1, 0, 0, 1, 0, 0
    ])

    received_bits = qpsk_demodulation(s)

    ber = calculate_ber(original_bits, received_bits)

    print("Original bits:", original_bits)
    print("Recovered bits:", received_bits)
    print("BER:", ber)