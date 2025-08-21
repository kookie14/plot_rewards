import numpy as np
import matplotlib.pyplot as plt

# Given parameters
rst = 0.6    # ratio of stance phase
fc = 1.0       # frequency of gait cycle
delta_tau = 0  # phase offset

# Time array
t = np.linspace(0, 1, 2000)  # two gait cycles

# τ_i = (f_c * t + Δτ_i) mod 1
tau_i = (fc * t + delta_tau + 0.5) % 1 

# τ_i' piecewise
tau_i_prime = np.piecewise(
    tau_i,
    [tau_i <= rst, tau_i > rst],
    [lambda tau: 0.5 * tau / rst,
     lambda tau: 0.5 + 0.5 * (tau - rst) / (1 - rst)]
)

# Sigmoid function
def sigmoid(x):
    return -1 / (1 + np.exp(-x))

# C_i(τ_i') = sigmoid(10 * sin(2π τ_i'))
k_frcL = sigmoid(7* np.sin(2 * np.pi * tau_i_prime))

# Plot
plt.figure(figsize=(8, 4))
plt.plot(t, k_frcL, label=r"$k_{frc, R}$")
plt.xlabel("Time $t$ (s)")
plt.ylabel(r"$k_{frc, R}$")
plt.title(r"Gait Cycle Penalty Function $k_{frc, R}$")
plt.grid(True)
plt.legend()
plt.savefig("gait_clock_right.png")