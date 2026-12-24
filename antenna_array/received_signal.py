import numpy as np


def received_signal(a, s):

    X = np.outer(a, s)

    return X