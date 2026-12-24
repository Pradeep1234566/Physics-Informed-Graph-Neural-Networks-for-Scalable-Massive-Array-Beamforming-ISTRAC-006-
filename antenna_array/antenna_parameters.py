"""
This module calculates the physical parameters required for
modelling a Uniform Linear Array (ULA). The wavelength is
determined using the carrier frequency and propagation velocity.
The antenna spacing is selected as half the wavelength to
minimize spatial aliasing. The path difference, propagation
time delay and phase difference between adjacent antenna
elements are calculated based on the angle of arrival of the
incoming signal.
"""

import numpy as np


def antenna_parameters(fc=3e9, theta=30):

    # Speed of electromagnetic waves
    c = 3e8

    # Calculate wavelength
    wavelength = c / fc

    # Half-wavelength antenna spacing
    d = wavelength / 2

    # Convert angle from degrees to radians
    theta_rad = np.deg2rad(theta)

    # Calculate path difference
    path_difference = d * np.sin(theta_rad)

    # Calculate propagation time delay
    time_delay = path_difference / c

    # Calculate phase difference
    phase_difference = (
        2 * np.pi * path_difference
    ) / wavelength

    return wavelength, d, time_delay, phase_difference


if __name__ == "__main__":

    fc = 3e9
    theta = 30

    wavelength, d, delay, phase = antenna_parameters(
        fc, theta
    )

    print("Carrier frequency:", fc, "Hz")

    print("Wavelength:", wavelength, "m")

    print("Antenna spacing:", d, "m")

    print("Time delay:", delay, "seconds")

    print("Phase difference in radians:", phase)

    print("Phase difference in degrees:",
          np.rad2deg(phase))