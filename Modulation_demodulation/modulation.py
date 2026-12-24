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