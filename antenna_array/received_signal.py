"""
This module simulates the reception of a transmitted QPSK signal by
multiple antenna elements in a Uniform Linear Array (ULA). The outer
product of the steering vector and the transmitted signal is calculated
to generate a two-dimensional received signal matrix. Each row of the
matrix represents the signal received by an individual antenna, while
each column represents a particular symbol instant. The module captures
the spatial phase differences introduced by the angle of arrival under
an ideal narrowband propagation model. The resulting matrix forms the
foundation for subsequent noise addition, interference modelling,
covariance estimation and beamforming operations.
"""



import numpy as np


def received_signal(a, s):

    X = np.outer(a, s)

    return X