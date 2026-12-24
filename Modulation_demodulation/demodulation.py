import numpy as np
import matplotlib.pyplot as plt

# Fix the random seed so the generated bit stream is repeatable.
np.random.seed(42)

# QPSK system parameters. Each symbol carries log2(M) bits.

N = 10000
M = 4
k = int(np.log2(M))

Rb = 6000
Rs = Rb / k
Ts = 1 / Rs

print("Number of bits:", N)
print("Modulation order:", M)
print("Bits per symbol:", k)
print("Bit rate:", Rb)
print("Symbol rate:", Rs)
print("Symbol duration:", Ts)

# Generate the input bit stream and group bits into pairs for QPSK mapping.
bits = np.random.randint(0, 2, N)

print("First 20 bits:", bits[:20])
print("Shape:", bits.shape)

bit_pairs = bits.reshape(-1, 2)

print("First 10 bit pairs:")
print(bit_pairs[:10])

print("Shape:", bit_pairs.shape)

# QPSK carries two bits per symbol: the first bit selects the I (in-phase)
# component and the second bit selects the Q (quadrature) component.
# For example, (0, 1) maps to I = -1 and Q = +1. Map each bit to -1 or +1,
# then divide by sqrt(2) later so every constellation point has unit energy.
I = 2 * bit_pairs[:, 0] - 1  # I-axis: -1 for bit 0, +1 for bit 1
Q = 2 * bit_pairs[:, 1] - 1  # Q-axis: -1 for bit 0, +1 for bit 1

print("I components:", I[:10])
print("Q components:", Q[:10])

s = (I + 1j * Q) / np.sqrt(2)

print("First 10 QPSK symbols:")
print(s[:10])

print("Signal shape:", s.shape)
# Measure the average power of the generated symbols.
signal_power = np.mean(np.abs(s)**2)

print("Average signal power:", signal_power)

# Display the transmitted symbols in the complex plane as a QPSK constellation.
plt.figure(figsize=(6, 6))

plt.scatter(
    s.real,
    s.imag,
    color='blue',
    s=80
)

plt.axhline(0, color='black', linewidth=0.8)
plt.axvline(0, color='black', linewidth=0.8)

plt.xlabel("In-phase Component")
plt.ylabel("Quadrature Component")

plt.title("Transmitted QPSK Constellation")

plt.xlim(-1.5, 1.5)
plt.ylim(-1.5, 1.5)

plt.grid(True)
plt.axis('equal')

plt.show()


received_bits = np.zeros(N, dtype=int)

received_bits[0::2] = (s.real > 0).astype(int)
received_bits[1::2] = (s.imag > 0).astype(int)

errors = np.sum(bits != received_bits)

BER = errors / N

print("Original bits:", bits[:20])
print("Recovered bits:", received_bits[:20])
print("Number of errors:", errors)
print("BER:", BER)