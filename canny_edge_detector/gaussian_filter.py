import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Parameters
sigma = 1.0
size = 5   # grid size
x = np.linspace(-size, size, 100)
y = np.linspace(-size, size, 100)
X, Y = np.meshgrid(x, y)

# Gaussian
G = (1/(2*np.pi*sigma**2)) * np.exp(-(X**2 + Y**2)/(2*sigma**2))

# First derivatives
Gx = -(X/(2*np.pi*sigma**4)) * np.exp(-(X**2+Y**2)/(2*sigma**2))
Gy = -(Y/(2*np.pi*sigma**4)) * np.exp(-(X**2+Y**2)/(2*sigma**2))

# Second derivatives
Gxx = ((X**2 - sigma**2)/(2*np.pi*sigma**6)) * np.exp(-(X**2+Y**2)/(2*sigma**2))
Gyy = ((Y**2 - sigma**2)/(2*np.pi*sigma**6)) * np.exp(-(X**2+Y**2)/(2*sigma**2))
Gxy = ((X*Y)/(2*np.pi*sigma**6)) * np.exp(-(X**2+Y**2)/(2*sigma**2))

# Laplacian
LoG = ((X**2 + Y**2 - 2*sigma**2)/(2*np.pi*sigma**6)) * np.exp(-(X**2+Y**2)/(2*sigma**2))

# Plot
fig = plt.figure(figsize=(12,8))

plots = [(G, "Gaussian"),
         (Gx, "dG/dx"),
         (Gy, "dG/dy"),
         (Gxx, "d²G/dx²"),
         (Gyy, "d²G/dy²"),
         (LoG, "Laplacian of Gaussian")]

for i, (Z, title) in enumerate(plots, 1):
    ax = fig.add_subplot(2, 3, i, projection='3d')
    ax.plot_surface(X, Y, Z, cmap='viridis', linewidth=0, antialiased=True)
    ax.set_title(title)
    ax.set_zlim(-0.2, 0.2) 
    ax.view_init(elev=30, azim=60)  #viewing angle

plt.tight_layout()

# Save 
plt.savefig("gaussian_derivatives.png", dpi=300, bbox_inches='tight')
plt.show()
