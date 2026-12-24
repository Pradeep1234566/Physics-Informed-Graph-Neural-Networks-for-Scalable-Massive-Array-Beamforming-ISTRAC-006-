import numpy as np

from Modulation_demodulation.modulation import qpsk_modulation

from Modulation_demodulation.demodulation import (
    qpsk_demodulation,
    calculate_ber
)

from antenna_array.antenna_parameters import antenna_parameters

from antenna_array.steering_vector import steering_vector

from antenna_array.received_signal import received_signal


np.random.seed(42)

# System specifications

N = 10000
num_antennas = 4
fc = 3e9
theta = 30


# Step 1: QPSK modulation

bits, s = qpsk_modulation(N)


# Step 2: Antenna parameters

wavelength, d, delay, phase = antenna_parameters(
    fc, theta
)


# Step 3: Steering vector

a = steering_vector(num_antennas, phase)


# Step 4: Received signal matrix

X = received_signal(a, s)


# Step 5: Direct signal addition

combined_signal = np.sum(X, axis=0)


# Display results

print("Transmitted signal shape:", s.shape)

print("Wavelength:", wavelength)

print("Antenna spacing:", d)

print("Phase difference:", np.rad2deg(phase))

print("Steering vector:", np.round(a, 4))

print("Received signal shape:", X.shape)

print("Combined signal power:",
      np.mean(np.abs(combined_signal)**2))


# Verify modulation and demodulation

received_bits = qpsk_demodulation(s)

ber = calculate_ber(bits, received_bits)

print("Modulation verification BER:", ber)