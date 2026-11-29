# Usage: python plot_states.py <file.npz> [num_patterns]
# Plots the first num_patterns (default 16) final states u_end of any simulation .npz
import sys
import numpy as np
import matplotlib.pyplot as plt

npz_name = sys.argv[1]
num_patterns = int(sys.argv[2]) if len(sys.argv) > 2 else 16

with np.load(npz_name) as data:
    u_end = data['u_end'][:num_patterns]

cols = int(np.ceil(np.sqrt(len(u_end))))
rows = int(np.ceil(len(u_end) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(3.5*cols, 3.5*rows), squeeze=False,
                         subplot_kw={'projection': '3d'})
for ax in axes.ravel():
    ax.axis('off')
y, x = np.mgrid[0:u_end.shape[1], 0:u_end.shape[2]]
for k, (ax, u) in enumerate(zip(axes.ravel(), u_end)):
    ax.axis('on')
    ax.plot_surface(x, y, u, cmap='viridis', rstride=2, cstride=2, linewidth=0)
    ax.set_xlabel('x', fontsize=8)
    ax.set_ylabel('y', fontsize=8)
    ax.set_zlabel('u', fontsize=8)
    ax.tick_params(labelsize=6)
    ax.set_title(f'Pattern {k}', fontsize=9)

fig.tight_layout()
out_name = npz_name.removesuffix('.npz') + '_states.png'
fig.savefig(out_name, dpi=150)
print(f'Saved {out_name}')
