
"""
This module generates the transmitted communication signal using
Quadrature Phase Shift Keying (QPSK) modulation. A random binary
sequence is generated and grouped into pairs of two bits. These
bits are converted into bipolar In-phase (I) and Quadrature (Q)
components and combined to form complex baseband symbols. The
resulting signal is normalized to maintain unit average symbol
energy and represents the desired satellite communication signal.
"""

import numpy as np
import matplotlib.pyplot as plt


def qpsk_modulation(N=10000):

    if N % 2 != 0:
        raise ValueError("Number of bits must be even")

    # Generate random binary data
    bits = np.random.randint(0, 2, N)

    # Group bits into pairs
    bit_pairs = bits.reshape(-1, 2)

    # Generate In-phase and Quadrature components
    I = 2 * bit_pairs[:, 0] - 1
    Q = 2 * bit_pairs[:, 1] - 1

    # Generate normalized QPSK symbols
    s = (I + 1j * Q) / np.sqrt(2)

    return bits, s


if __name__ == "__main__":

    np.random.seed(42)

    bits, s = qpsk_modulation()

    print("First 20 bits:")
    print(bits[:20])

    print("\nFirst 10 QPSK symbols:")
    print(s[:10])

    print("\nSignal shape:", s.shape)

    print("Average signal power:",
          np.mean(np.abs(s)**2))

    # Plot constellation diagram
    plt.figure(figsize=(6, 6))

    plt.scatter(s.real, s.imag, color="blue", s=60)

    plt.axhline(0, color="black", linewidth=0.8)
    plt.axvline(0, color="black", linewidth=0.8)

    plt.xlabel("In-phase")
    plt.ylabel("Quadrature")
    plt.title("QPSK Constellation Diagram")

    plt.xlim(-1.5, 1.5)
    plt.ylim(-1.5, 1.5)

    plt.gca().set_aspect("equal")
    plt.grid(True)

    plt.show()