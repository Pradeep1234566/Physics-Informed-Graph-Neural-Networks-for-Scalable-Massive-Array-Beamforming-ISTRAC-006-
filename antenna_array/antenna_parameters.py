"""
This module calculates the physical parameters required for modelling
a Uniform Linear Array (ULA). The wavelength is determined using the
carrier frequency and the speed of propagation of electromagnetic waves.
The antenna spacing is selected as half the wavelength to minimize
spatial aliasing. Based on the angle of arrival of the incoming signal,
the path difference, propagation time delay and phase difference between
adjacent antenna elements are calculated. These parameters establish
the physical relationship between antenna elements and form the basis
for steering vector generation and spatial signal processing.
"""


# NumPy provides angle conversion and trigonometric functions.
import numpy as np


# Calculate wavelength, element spacing, time delay, and phase difference.
def antenna_parameters(fc=3e9, theta=30):

    # Approximate the speed of light in meters per second.
    c = 3e8

    # Calculate wavelength using lambda = c / f.
    wavelength = c / fc

    # Use half-wavelength spacing, which is common in antenna arrays.
    d = wavelength / 2

    # NumPy trigonometric functions require angles in radians.
    theta_rad = np.deg2rad(theta)

    # Find the extra path traveled between adjacent elements:
    # path difference = spacing * sin(arrival angle).
    path_difference = d * np.sin(theta_rad)

    # Divide the path difference by the wave speed to get time delay.
    time_delay = path_difference / c

    # Convert the path difference to phase difference in radians:
    # phase = 2*pi*path difference/wavelength.
    phase_difference = (
        2 * np.pi * path_difference
    ) / wavelength

    # Return the calculated parameters to the caller.
    return wavelength, d, time_delay, phase_difference


# Run the demonstration only when this file is executed directly.
if __name__ == "__main__":

    # Use the default frequency and incidence angle from the function.
    wavelength, d, delay, phase = antenna_parameters()

    # Print the wavelength in meters.
    print("Wavelength:", wavelength)

    # Print the spacing between adjacent antenna elements in meters.
    print("Antenna spacing:", d)

    # Print the propagation delay in seconds.
    print("Time delay:", delay)

    # Convert phase from radians to degrees for easier reading.
    print("Phase difference:", np.rad2deg(phase))