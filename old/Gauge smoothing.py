import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

"""Create and diagonalize the hamiltonian in momentum space"""
def hamiltonian(kx, ky): # A function of kx, ky and parameters
    
    t11x, t12x, t21x, t22x, t1y, t2y, e, l = 1, 3.5, 3.5, 1, 2, 1.5, 1, 1 # nontrivial band

    # First neighbour hopping terms
    q1x = t11x + t12x * np.exp(1j * kx)
    q2x = t21x + t22x * np.exp(1j * kx)
    qpy = t1y + t2y * np.exp(1j * ky)
    qmy = t1y - t2y * np.exp(1j * ky)
    H_0 = np.array([[e, q1x.conjugate(), qpy.conjugate(), 0],
                    [q1x, e, 0, qmy.conjugate()],
                    [qpy, 0, -e, q2x.conjugate()],
                    [0, qmy, q2x, -e]])
    
    # Second neighbour hopping terms
    p1 = np.array([[0, 1], [1, 0]])
    p2 = np.array([[0, -1j], [1j, 0]])
    H_1 = l * (np.cos(ky) * np.kron(p1, p2) + np.sin(ky) * np.kron(p2, p2))

    return H_0 + H_1

# def hamiltonian(kx, ky, t=0.4, a=2): # Note a
#     H = np.array([[2 * t * np.cos(ky * a), t * np.exp(-1j * kx * a), 0, t * np.exp(1j * kx * a)],
#                 [t * np.exp(1j * kx * a), 2 * t * np.cos(ky * a + np.pi / 4), t * np.exp(-1j * kx * a), 0],
#                 [0, t * np.exp(1j * kx * a), 2 * t * np.cos(ky * a + np.pi / 2), t * np.exp(1j * kx * a)],
#                 [t * np.exp(-1j * kx * a), 0, t * np.exp(1j * kx * a), 2 * t * np.cos(ky * a + 3 * np.pi / 4)]])
#     return H
def plot_wavefunction_components(psi):
    # Plot all 4 components of your wavefunction
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    # Setup k-space grid
    kx = np.linspace(-np.pi, np.pi, N)
    ky = np.linspace(-np.pi, 0, N//2)
    KX, KY = np.meshgrid(kx, ky)

    # Plot real and imaginary parts of each component
    for component in range(4):
        # Real part
        real_data = np.real(psi[:, :, component])
        contour_real = axes[0, component].contourf(KX, KY, real_data.T, levels=20, cmap='RdBu_r')
        axes[0, component].set_title(f'Re[ψ_{component+1}]')
        axes[0, component].set_xlabel('kx')
        if component == 0:
            axes[0, component].set_ylabel('ky')
        plt.colorbar(contour_real, ax=axes[0, component])
        
        # Imaginary part  
        imag_data = np.imag(psi[:, :, component])
        contour_imag = axes[1, component].contourf(KX, KY, imag_data.T, levels=20, cmap='RdBu_r')
        axes[1, component].set_title(f'Im[ψ_{component+1}]')
        axes[1, component].set_xlabel('kx')
        if component == 0:
            axes[1, component].set_ylabel('ky')
        plt.colorbar(contour_imag, ax=axes[1, component])

    plt.suptitle('Wavefunction Components in k-space', fontsize=16)
    plt.tight_layout()
    plt.show()

def plot_wavefunction_components_3d(psi, part='real', title_suffix=''):
    """
    Plot all 4 components of the wavefunction in 3D subplots
    
    Parameters:
    psi: array of shape (N, N//2, 4) - wavefunctions at each k-point
    part: str ('real', 'imag', 'magnitude', 'phase') - which part to plot
    title_suffix: str - additional text for the title
    """
    
    # Setup k-space grid
    kx = np.linspace(-np.pi, np.pi, psi.shape[0])
    ky = np.linspace(-np.pi, 0, psi.shape[1])
    KX, KY = np.meshgrid(kx, ky)
    
    # Create figure with 2x2 subplots
    fig = plt.figure(figsize=(16, 12))
    
    for component in range(4):
        ax = fig.add_subplot(2, 2, component+1, projection='3d')
        
        # Extract the data based on the specified part
        if part == 'real':
            data = np.real(psi[:, :, component])
            label = f'Re[ψ_{component+1}]'
            cmap = 'viridis'
        elif part == 'imag':
            data = np.imag(psi[:, :, component])
            label = f'Im[ψ_{component+1}]'
            cmap = 'RdBu_r'
        elif part == 'magnitude':
            data = np.abs(psi[:, :, component])
            label = f'|ψ_{component+1}|'
            cmap = 'viridis'
        elif part == 'phase':
            data = np.angle(psi[:, :, component])
            label = f'arg(ψ_{component+1})'
            cmap = 'hsv'
        
        # Create surface plot
        surf = ax.plot_surface(KX, KY, data.T, cmap=cmap, alpha=1,
                              linewidth=0, antialiased=True)
        
        # Customize the plot
        ax.set_xlabel('kx')
        ax.set_ylabel('ky')
        ax.set_zlabel(label)
        ax.set_title(f'{label}')
        
        # Add colorbar
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
    
    plt.suptitle(f'Wavefunction Components in k-space (3D){title_suffix}', fontsize=16)
    plt.tight_layout()
    plt.show()

def gauge_fixing_parallel_transport(psi, smoothing_steps=100):
    """
    Apply gauge fixing using parallel transport method
    
    Parameters:
    psi: array of shape (N, N//2, 4) - wavefunctions at each k-point
    smoothing_steps: number of iterations for smoothing
    
    Returns:plot_wavefunction_components(psi_gauge_fixed)
    psi_fixed: gauge-fixed wavefunctions
    """
    psi_fixed = psi.copy()
    
    # Set reference point - fix gauge at (0,0)
    psi_fixed[0, 0] *= np.exp(-1j * np.angle(psi_fixed[0, 0, 0]))
    
    # Iterative smoothing process
    for step in range(smoothing_steps):
        for i in range(N):
            for j in range(N//2):
                if i == 0 and j == 0:
                    continue  # Skip reference point
                
                avg_phase = 0
                count = 0
                
                # Check all four neighbors with periodic boundary conditions
                neighbors = [(i-1, j), (i+1, j), (i, j-1), (i, j+1)]
                
                for ni, nj in neighbors:
                    # Apply periodic boundary conditions for kx direction
                    ni = ni % N
                    
                    # Check if ky neighbor is within bounds
                    if 0 <= nj < N//2:
                        # Calculate overlap with neighbor
                        overlap = np.vdot(psi_fixed[ni, nj], psi_fixed[i, j])
                        # Accumulate phase difference
                        avg_phase += np.angle(overlap)
                        count += 1
                
                # Apply average phase correction if we have neighbors
                if count > 0:
                    psi_fixed[i, j] *= np.exp(-1j * avg_phase / count)
    
    return psi_fixed



N = 100
psi = np.zeros((N, N//2, 4), dtype=complex)
Kx = np.arange(-np.pi, np.pi, 2*np.pi/N)
Ky = np.arange(-np.pi, 0, 2*np.pi/N) # Half of BZ
alpha = float(input("Enter alpha (0.1 to 1.0): "))

for i, kx in enumerate(Kx):
    for j, ky in enumerate(Ky):
        H = hamiltonian(kx, ky)
        eigenvalue, eigenvector = np.linalg.eig(H)
        psi[i, j] = eigenvector[:, np.argsort(np.real(eigenvalue))[0]]

        # Modify the gauge
        if np.real(psi[i, j, 0]) < 0:
            psi[i, j] = np.exp(2 * np.pi * 1j * alpha) * psi[i, j]        

plot_wavefunction_components(psi)
# # Apply gauge fixing to the wavefunctions
# smoothing_steps = 100
# psi_gauge_fixed = gauge_fixing_parallel_transport(psi, smoothing_steps)
# print("Gauge fixing completed using parallel transport method")
# print(f"Applied {smoothing_steps} smoothing iterations")

# # plot_wavefunction_components(psi_gauge_fixed)
# plot_wavefunction_components_3d(psi_gauge_fixed)




