"""
This module provides visualization functions for analysing
communication signals using constellation diagrams. It compares
the original transmitted signal, the directly combined antenna
signals and the recovered signal after Delay-and-Sum beamforming.
These visualizations demonstrate the effects of phase differences,
constructive and destructive interference, and signal recovery
through spatial filtering.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_constellation(s, X, y_das):

    # Direct summation without phase compensation
    combined_signal = np.sum(X, axis=0)

    signals = [
        s,
        combined_signal,
        y_das
    ]

    titles = [
        "Transmitted QPSK Signal",
        "Without Beamforming",
        "With DAS Beamforming"
    ]

    colors = [
        "blue",
        "red",
        "green"
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    for ax, signal, title, color in zip(
        axes, signals, titles, colors
    ):

        # Plot constellation points
        ax.scatter(
            signal.real,
            signal.imag,
            color=color,
            s=40,
            zorder=3
        )

        # Draw reference axes
        ax.axhline(
            0,
            color="black",
            linewidth=0.8
        )

        ax.axvline(
            0,
            color="black",
            linewidth=0.8
        )

        # Automatically adjust axis limits
        limit = max(
            1.5,
            1.2 * np.max(np.abs(signal))
        )

        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)

        ax.set_xlabel("In-phase Component")
        ax.set_ylabel("Quadrature Component")

        ax.set_title(title)

        ax.set_aspect("equal")
        ax.grid(True)

    plt.suptitle(
        "Delay-and-Sum Beamforming Analysis",
        fontsize=16
    )

    plt.tight_layout()
    plt.show()