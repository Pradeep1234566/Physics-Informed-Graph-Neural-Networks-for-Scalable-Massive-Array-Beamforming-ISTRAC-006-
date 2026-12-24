import numpy as np


def antenna_parameters(fc=3e9, theta=30):

    c = 3e8

    wavelength = c / fc

    d = wavelength / 2

    theta_rad = np.deg2rad(theta)

    path_difference = d * np.sin(theta_rad)

    time_delay = path_difference / c

    phase_difference = (
        2 * np.pi * path_difference
    ) / wavelength

    return wavelength, d, time_delay, phase_difference


if __name__ == "__main__":

    wavelength, d, delay, phase = antenna_parameters()

    print("Wavelength:", wavelength)

    print("Antenna spacing:", d)

    print("Time delay:", delay)

    print("Phase difference:", np.rad2deg(phase))