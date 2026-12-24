"""
This module performs QPSK demodulation and Bit Error Rate (BER) calculation.
The original binary information is recovered by examining the signs of
the real and imaginary components of the received complex symbols using
a zero-threshold decision rule. The recovered binary sequence is then
compared with the originally transmitted sequence to determine the
proportion of incorrectly received bits. This module verifies the
correctness of the modulation process and will subsequently be used to
evaluate the communication reliability of different beamforming algorithms.
"""


import numpy as np


def qpsk_demodulation(s):

    received_bits = np.zeros(
        2 * len(s),
        dtype=int
    )

    received_bits[0::2] = (s.real > 0).astype(int)

    received_bits[1::2] = (s.imag > 0).astype(int)

    return received_bits


def calculate_ber(bits, received_bits):

    return np.mean(bits != received_bits)