"""
This file serves as the central execution and integration module
for the Physics-Informed Graph Neural Networks for Scalable
Massive Array Beamforming project (ISTRAC-006). It defines the
communication system parameters and coordinates QPSK modulation,
antenna array modelling, steering vector generation, received
signal modelling, Delay-and-Sum beamforming and demodulation.
The performance of the beamforming system is evaluated using
signal power, Bit Error Rate (BER), Mean Squared Error (MSE)
and constellation diagrams. Subsequent development will include
noise modelling, interference generation, adaptive beamforming
and physics-informed Graph Neural Networks.
"""

import numpy as np

from Modulation_demodulation.modulation import (
    qpsk_modulation
)

from Modulation_demodulation.demodulation import (
    qpsk_demodulation,
    calculate_ber
)

from antenna_array.antenna_parameters import (
    antenna_parameters
)

from antenna_array.steering_vector import (
    steering_vector
)

from antenna_array.received_signal import (
    received_signal
)

from beamforming.delay_sum import (
    delay_sum
)

from visualization.constellation import (
    plot_constellation
)


def main():

    # Maintain reproducibility
    np.random.seed(42)

    # ---------------------------------------
    # 1. System specifications
    # ---------------------------------------

    N = 10000
    M = 4
    Rb = 6000

    num_antennas = 4

    fc = 3e9
    theta = 30

    k = int(np.log2(M))

    Rs = Rb / k
    Ts = 1 / Rs

    print("\n========== SYSTEM PARAMETERS ==========")

    print("Number of bits:", N)
    print("Modulation order:", M)
    print("Bits per symbol:", k)
    print("Bit rate:", Rb, "bps")
    print("Symbol rate:", Rs, "symbols/sec")
    print("Symbol duration:", Ts, "seconds")
    print("Number of antennas:", num_antennas)
    print("Carrier frequency:", fc, "Hz")
    print("Angle of Arrival:", theta, "degrees")

    # ---------------------------------------
    # 2. QPSK modulation
    # ---------------------------------------

    bits, s = qpsk_modulation(N)

    print("\n========== QPSK MODULATION ==========")

    print("First 20 transmitted bits:")
    print(bits[:20])

    print("\nFirst 5 QPSK symbols:")
    print(np.round(s[:5], 4))

    print("\nTransmitted signal shape:", s.shape)

    # ---------------------------------------
    # 3. Antenna parameters
    # ---------------------------------------

    wavelength, d, delay, phase = antenna_parameters(
        fc, theta
    )

    print("\n========== ANTENNA PARAMETERS ==========")

    print("Wavelength:", wavelength, "m")

    print("Antenna spacing:", d, "m")

    print("Time delay:", delay, "seconds")

    print("Phase difference:",
          np.round(np.rad2deg(phase), 4),
          "degrees")

    # ---------------------------------------
    # 4. Steering vector generation
    # ---------------------------------------

    a = steering_vector(
        num_antennas,
        phase
    )

    print("\n========== STEERING VECTOR ==========")

    print("Steering vector:")
    print(np.round(a, 4))

    print("\nSteering vector shape:", a.shape)

    print("\nPhase shifts in degrees:")
    print(np.round(np.angle(a, deg=True) % 360, 4))

    # ---------------------------------------
    # 5. Received signal generation
    # ---------------------------------------

    X = received_signal(a, s)

    print("\n========== RECEIVED SIGNAL ==========")

    print("Received signal shape:", X.shape)

    print("\nFirst received symbol at each antenna:")

    for i in range(num_antennas):

        print(
            f"Antenna {i+1}:",
            np.round(X[i, 0], 4)
        )

    # ---------------------------------------
    # 6. Direct summation
    # ---------------------------------------

    combined_signal = np.sum(X, axis=0)

    print("\n========== DIRECT SUMMATION ==========")

    print("First 5 combined symbols:")

    print(np.round(combined_signal[:5], 4))

    # ---------------------------------------
    # 7. Delay-and-Sum beamforming
    # ---------------------------------------

    y_das, w_das = delay_sum(X, a)

    print("\n========== DAS BEAMFORMING ==========")

    print("Beamforming weights:")
    print(np.round(w_das, 4))

    print("\nBeamformed signal shape:", y_das.shape)

    print("\nFirst 5 transmitted symbols:")
    print(np.round(s[:5], 4))

    print("\nFirst 5 recovered symbols:")
    print(np.round(y_das[:5], 4))

    # ---------------------------------------
    # 8. Signal power analysis
    # ---------------------------------------

    transmitted_power = np.mean(
        np.abs(s)**2
    )

    combined_power = np.mean(
        np.abs(combined_signal)**2
    )

    beamformed_power = np.mean(
        np.abs(y_das)**2
    )

    print("\n========== POWER ANALYSIS ==========")

    print("Transmitted signal power:",
          transmitted_power)

    print("Without beamforming:",
          combined_power)

    print("With DAS beamforming:",
          beamformed_power)

    # ---------------------------------------
    # 9. QPSK demodulation
    # ---------------------------------------

    received_bits_das = qpsk_demodulation(y_das)

    print("\n========== DEMODULATION ==========")

    print("Original bits:")
    print(bits[:20])

    print("\nRecovered bits:")
    print(received_bits_das[:20])

    # ---------------------------------------
    # 10. Performance evaluation
    # ---------------------------------------

    ber_das = calculate_ber(
        bits,
        received_bits_das
    )

    mse_das = np.mean(
        np.abs(s - y_das)**2
    )

    print("\n========== PERFORMANCE ==========")

    print("Bit Error Rate:", ber_das)

    print("Mean Squared Error:", mse_das)

    # ---------------------------------------
    # 11. Automated verification
    # ---------------------------------------

    if np.allclose(s, y_das) and ber_das == 0:

        print("\nPASS: Signal recovered successfully")

    else:

        print("\nFAIL: Signal recovery unsuccessful")

    # ---------------------------------------
    # 12. Visualization
    # ---------------------------------------

    plot_constellation(
        s,
        X,
        y_das
    )


if __name__ == "__main__":

    main()