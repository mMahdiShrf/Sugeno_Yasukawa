import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # ensures 3D plotting works

# Create the output directory if it doesn't exist
os.makedirs("dataset", exist_ok=True)

###############################################################################
#                                COMMON SETTINGS
###############################################################################
num_points = 16
x_vals = np.linspace(-10, 10, num_points)
y_vals = np.linspace(-10, 10, num_points)

###############################################################################
#                         1) SINC DATASET (HALVED FREQUENCY)
###############################################################################
X_sinc, Y_sinc = np.meshgrid(x_vals, y_vals)

# Distance from origin
R_sinc = np.sqrt(X_sinc**2 + Y_sinc**2)

# Halved-frequency sinc: Z = sin(R/2) / (R/2), handling R=0
Z_sinc = np.zeros_like(R_sinc)
Z_sinc[R_sinc == 0] = 1.0
nonzero_indices = (R_sinc != 0)
Z_sinc[nonzero_indices] = np.sin(R_sinc[nonzero_indices] / 2) / (R_sinc[nonzero_indices] / 2)

# Two dummy variables
dummy1_sinc = np.random.uniform(1, 2, size=Z_sinc.size)
dummy2_sinc = np.random.uniform(5, 10, size=Z_sinc.size)

# Flatten into shape (256,)
x_sinc_flat = X_sinc.ravel()
y_sinc_flat = Y_sinc.ravel()
z_sinc_flat = Z_sinc.ravel()

# Combine into (256, 5): [x, y, dummy1, dummy2, z]
dataset_sinc = np.column_stack((x_sinc_flat, y_sinc_flat, dummy1_sinc, dummy2_sinc, z_sinc_flat))

# Plot the SINC dataset
fig1 = plt.figure(figsize=(8, 6))
ax1 = fig1.add_subplot(111, projection='3d')
surf_sinc = ax1.plot_surface(X_sinc, Y_sinc, Z_sinc, cmap='viridis', edgecolor='none')
ax1.set_title('1) 2D Sinc (Halved Frequency) - 256 Points')
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_zlabel('Z')
fig1.colorbar(surf_sinc, ax=ax1, shrink=0.5, aspect=10)
plt.show()

# Print dataset shape only
print("======== FIRST DATASET: SINC (HALVED FREQUENCY) ========")
print(f"dataset_sinc shape: {dataset_sinc.shape}")

# Save to CSV in "dataset" folder
np.savetxt(
    "dataset/sinc_halved_freq_dataset.csv",
    dataset_sinc,
    delimiter=",",
    header="x,y,dummy1,dummy2,z",
    comments=""
)

###############################################################################
#                           2) SADDLE FUNCTION DATASET
###############################################################################
X_saddle, Y_saddle = np.meshgrid(x_vals, y_vals)

# Saddle function: Z = x^2 - y^2
Z_saddle = X_saddle**2 - Y_saddle**2

# Two dummy variables
dummy1_saddle = np.random.uniform(1, 2, size=Z_saddle.size)
dummy2_saddle = np.random.uniform(5, 10, size=Z_saddle.size)

# Flatten
x_saddle_flat = X_saddle.ravel()
y_saddle_flat = Y_saddle.ravel()
z_saddle_flat = Z_saddle.ravel()

# Combine
dataset_saddle = np.column_stack((x_saddle_flat, y_saddle_flat, dummy1_saddle, dummy2_saddle, z_saddle_flat))

# Plot the SADDLE dataset
fig2 = plt.figure(figsize=(8, 6))
ax2 = fig2.add_subplot(111, projection='3d')
surf_saddle = ax2.plot_surface(X_saddle, Y_saddle, Z_saddle, cmap='coolwarm', edgecolor='none')
ax2.set_title('2) Saddle Function (x^2 - y^2) - 256 Points')
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_zlabel('Z')
fig2.colorbar(surf_saddle, ax=ax2, shrink=0.5, aspect=10)
plt.show()

# Print dataset shape only
print("======== SECOND DATASET: SADDLE FUNCTION ========")
print(f"dataset_saddle shape: {dataset_saddle.shape}")

# Save to CSV in "dataset" folder
np.savetxt(
    "dataset/saddle_dataset.csv",
    dataset_saddle,
    delimiter=",",
    header="x,y,dummy1,dummy2,z",
    comments=""
)

###############################################################################
#              3) COS(X/5)*SIN(Y/5) DATASET
###############################################################################
X_cos_sin, Y_cos_sin = np.meshgrid(x_vals, y_vals)

# Z = cos(x/5) * sin(y/5)
Z_cos_sin = np.cos(X_cos_sin / 5) * np.sin(Y_cos_sin / 5)

# Two dummy variables
dummy1_cos_sin = np.random.uniform(1, 2, size=Z_cos_sin.size)
dummy2_cos_sin = np.random.uniform(5, 10, size=Z_cos_sin.size)

# Flatten
x_cos_sin_flat = X_cos_sin.ravel()
y_cos_sin_flat = Y_cos_sin.ravel()
z_cos_sin_flat = Z_cos_sin.ravel()

# Combine
dataset_cos_sin = np.column_stack((
    x_cos_sin_flat, 
    y_cos_sin_flat, 
    dummy1_cos_sin, 
    dummy2_cos_sin, 
    z_cos_sin_flat
))

# Plot the cos(x/5)*sin(y/5) dataset
fig3 = plt.figure(figsize=(8, 6))
ax3 = fig3.add_subplot(111, projection='3d')
surf_cos_sin = ax3.plot_surface(X_cos_sin, Y_cos_sin, Z_cos_sin, cmap='plasma', edgecolor='none')
ax3.set_title('3) cos(x/5)*sin(y/5) - 256 Points')
ax3.set_xlabel('X')
ax3.set_ylabel('Y')
ax3.set_zlabel('Z')
fig3.colorbar(surf_cos_sin, ax=ax3, shrink=0.5, aspect=10)
plt.show()

# Print dataset shape only
print("======== THIRD DATASET: cos(x/5)*sin(y/5) ========")
print(f"dataset_cos_sin shape: {dataset_cos_sin.shape}")

# Save to CSV in "dataset" folder
np.savetxt(
    "dataset/cos_sin_dataset.csv",
    dataset_cos_sin,
    delimiter=",",
    header="x,y,dummy1,dummy2,z",
    comments=""
)
