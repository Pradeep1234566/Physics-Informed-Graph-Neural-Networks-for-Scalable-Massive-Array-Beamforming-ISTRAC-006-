"""
This file serves as the central execution and integration module for the
Physics-Informed Graph Neural Networks for Scalable Massive Array
Beamforming project (ISTRAC-006). It defines the communication system
parameters and coordinates the execution of individual modules responsible
for QPSK modulation, antenna parameter calculation, steering vector
generation, received signal modelling and demodulation. The current
implementation investigates the effect of spatial phase differences on
signal reception and demonstrates constructive and destructive interference
through direct signal addition. Subsequent development will integrate
noise and interference modelling, conventional beamforming algorithms,
graph construction, physics-informed neural networks and comparative
performance evaluation to investigate the scalability, computational
efficiency and robustness of the proposed beamforming system.
"""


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