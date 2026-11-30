# To run in slurm (safe to erase though)
import os
_n = os.environ.get("SLURM_CPUS_PER_TASK") or str(len(os.sched_getaffinity(0)))
os.environ["NUMBA_NUM_THREADS"] = _n
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
print(f"Numba threads: {_n}", flush=True)


# ------------------------------
# IMPORTS
# ------------------------------
import numpy as np
from numba import njit, prange
import matplotlib
matplotlib.use("Agg")   # no display in slurm
import matplotlib.pyplot as plt



# ------------------------------
# Auxiliary functions
# ------------------------------


def read_parameters():
    with open('existance_homog_field_simulator_config.txt') as f:
        return dict(line.strip().split('=') for line in f if line.strip())




@njit
def laplacian(state):
    L = state.shape[0]
    out = np.empty(shape=(L,L))
    for i in range(L):
        for j in range(L):
            out[i,j] = state[(i+1)%L, j] + state[i-1, j] + state[i, (j+1)%L] + state[i, j-1] - 4*state[i,j]
    return out


@njit
def simulate(length, a, dv, max_time, local_seed, num_snaps):
    np.random.seed(local_seed)

    delta_time = min(0.01, 0.1/dv)
    num_iters = int(max_time/delta_time)

    # Iterations at which sigma_u is recorded: 0, N/10, 2N/10, ..., N  (num_snaps points)
    snap_iters = np.empty(num_snaps, dtype=np.int64)
    for k in range(num_snaps):
        snap_iters[k] = int(k * num_iters / (num_snaps - 1) + 0.5)

    sigma_u = np.empty(num_snaps)

    u_old = 2 + np.random.uniform(low = -1.0, high = 1.0, size = (length, length))
    v_old = 2 + np.random.uniform(low = -1.0, high = 1.0, size = (length, length))

    sigma_u[0] = np.std(u_old)
    next_snap = 1

    for n in range(1, num_iters + 1):
        lap_u = laplacian(u_old)
        lap_v = laplacian(v_old)

        u_new = u_old + delta_time*( a * ( u_old + v_old - 4) - 0.5 * (u_old - 2)**3 + lap_u )
        v_new = v_old + delta_time*( 6 - (2 * u_old + v_old) + dv * lap_v)

        u_old, v_old = u_new, v_new

        while next_snap < num_snaps and n == snap_iters[next_snap]:
            sigma_u[next_snap] = np.std(u_old)
            next_snap += 1

    return sigma_u


@njit(parallel=True)
def run_simulations(length, array_a, array_dv, max_time, seeds, num_snaps):
    num_simuls = len(array_a)
    sigma_u = np.empty(shape = (num_simuls, num_snaps))

    for idx_simul in prange(num_simuls):
        sigma_u[idx_simul] = simulate(length, array_a[idx_simul], array_dv[idx_simul], max_time,
                                      seeds[idx_simul], num_snaps)
    return sigma_u




# ------------------------------
# Read parameters of simulation
# ------------------------------
p = read_parameters()
LENGTH        = int(p['length'])
A_MIN         = float(p['a_min'])     # 0.1
A_MAX         = float(p['a_max'])     # 1.0
DV_MIN        = float(p['dv_min'])    # 10
DV_MAX        = float(p['dv_max'])    # 70
T_MAX         = float(p['t_max'])
NUM_SIMULS    = int(p['num_simuls'])
NPZ_SAVE_NAME = p['npz_save_name']
GLOBAL_SEED   = int(p['global_seed'])

NUM_SNAPS = 11   # t = 0, T/10, 2T/10, ..., T
NUM_PLOT  = 20   # curves in the sigma vs t plot











# ------------------------------
# Sample parameters from uniform prior
# ------------------------------

global_rng = np.random.default_rng(seed = GLOBAL_SEED)

array_a  = global_rng.uniform(low = A_MIN,  high = A_MAX,  size = NUM_SIMULS)
array_dv = global_rng.uniform(low = DV_MIN, high = DV_MAX, size = NUM_SIMULS)
array_local_seeds = global_rng.integers(low = 1, high = 10_000_000, size = NUM_SIMULS)







# ------------------------------
# Parallel simulations
# ------------------------------

sigma_u = run_simulations(LENGTH, array_a, array_dv, T_MAX, array_local_seeds, NUM_SNAPS)







# ------------------------------
# Save data
# ------------------------------
# sigma_u: shape (NUM_SIMULS, NUM_SNAPS), at t = linspace(0, T_MAX, NUM_SNAPS)
np.savez(NPZ_SAVE_NAME, a=array_a, dv=array_dv, sigma_u=sigma_u)







# ------------------------------
# Plot sigma_u vs t for NUM_PLOT random simulations (coloured by a)
# ------------------------------
times = np.linspace(0, T_MAX, NUM_SNAPS)
idx_plot = global_rng.choice(NUM_SIMULS, size = min(NUM_PLOT, NUM_SIMULS), replace = False)

cmap = plt.get_cmap("viridis")
norm = plt.Normalize(vmin = A_MIN, vmax = A_MAX)

fig, ax = plt.subplots(figsize = (7, 4.5), dpi = 150)
for i in idx_plot:
    ax.plot(times, sigma_u[i], color = cmap(norm(array_a[i])), lw = 1.5,
            marker = "o", ms = 3, alpha = 0.9)

sm = plt.cm.ScalarMappable(cmap = cmap, norm = norm)
fig.colorbar(sm, ax = ax, label = r"$a$")

ax.set_xlabel(r"$t$")
ax.set_ylabel(r"$\sigma_u$")
ax.set_title(rf"$\sigma_u(t)$ for {len(idx_plot)} random simulations")
ax.grid(alpha = 0.3, lw = 0.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()

plot_name = os.path.splitext(NPZ_SAVE_NAME)[0] + "_sigma_vs_t.png"
fig.savefig(plot_name)
print(f"Saved {NPZ_SAVE_NAME} and {plot_name}", flush=True)