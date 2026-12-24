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