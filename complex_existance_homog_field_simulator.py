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



# ------------------------------
# Auxiliary functions
# ------------------------------


def read_parameters():
    with open('complex_existance_homog_field_simulator_config.txt') as f:
        return dict(line.strip().split('=') for line in f if line.strip())


def F(p, q, case):
    # Shape of the region where patterns form: F > 0 <=> a > a_c
    if case == 1:   # disk of radius 0.2 centered at (0.3, 0.6), plus the strip p > 0.75
        return np.maximum(0.2 - np.sqrt((p - 0.3)**2 + (q - 0.6)**2), p - 0.75)
    else:           # annulus 0.2 < rho < 0.4 around (0.5, 0.5)
        rho = np.sqrt((p - 0.5)**2 + (q - 0.5)**2)
        return np.minimum(rho - 0.2, 0.4 - rho)


def a_of_pq(p, q, case, dv, delta, width):
    a_c = (3 + 2*np.sqrt(2)) / dv
    return a_c + delta * np.tanh(F(p, q, case) / width)




@njit
def laplacian(state):
    L = state.shape[0]
    out = np.empty(shape=(L,L))
    for i in range(L):
        for j in range(L):
            out[i,j] = state[(i+1)%L, j] + state[i-1, j] + state[i, (j+1)%L] + state[i, j-1] - 4*state[i,j]
    return out


@njit
def simulate(length, a, dv, max_time, local_seed):
    np.random.seed(local_seed)

    delta_time = min(0.01, 0.1/dv)
    num_iters = int(max_time/delta_time)

    u_old = 2 + np.random.uniform(low = -1.0, high = 1.0, size = (length, length))
    v_old = 2 + np.random.uniform(low = -1.0, high = 1.0, size = (length, length))

    for _ in range(num_iters):
        lap_u = laplacian(u_old)
        lap_v = laplacian(v_old)

        u_new = u_old + delta_time*( a * ( u_old + v_old - 4) - 0.5 * (u_old - 2)**3 + lap_u )
        v_new = v_old + delta_time*( 6 - (2 * u_old + v_old) + dv * lap_v)

        u_old, v_old = u_new, v_new
    return np.std(u_old)


@njit(parallel=True)
def run_simulations(length, array_a, array_dv, max_time, seeds):
    num_simuls = len(array_a)
    sigma_T = np.empty(num_simuls)

    for idx_simul in prange(num_simuls):
        sigma_T[idx_simul] = simulate(length, array_a[idx_simul], array_dv[idx_simul], max_time,
                                      seeds[idx_simul])
    return sigma_T




# ------------------------------
# Read parameters of simulation
# ------------------------------
p = read_parameters()
LENGTH        = int(p['length'])
DV            = float(p['dv'])        # 20
DELTA         = float(p['delta'])     # 0.2
WIDTH         = float(p['width'])     # 0.05
F_CASE        = int(p['f_case'])      # 1 or 2
T_MAX         = float(p['t_max'])
NUM_SIMULS    = int(p['num_simuls'])
NPZ_SAVE_NAME = p['npz_save_name']
GLOBAL_SEED   = int(p['global_seed'])




# ------------------------------
# Sample parameters from uniform prior
# ------------------------------

global_rng = np.random.default_rng(seed = GLOBAL_SEED)

array_p  = global_rng.uniform(low = 0.0, high = 1.0, size = NUM_SIMULS)
array_q  = global_rng.uniform(low = 0.0, high = 1.0, size = NUM_SIMULS)
array_a  = a_of_pq(array_p, array_q, F_CASE, DV, DELTA, WIDTH)
array_dv = np.full(NUM_SIMULS, DV)
array_local_seeds = global_rng.integers(low = 1, high = 10_000_000, size = NUM_SIMULS)




# ------------------------------
# Parallel simulations
# ------------------------------

sigma_T = run_simulations(LENGTH, array_a, array_dv, T_MAX, array_local_seeds)




# ------------------------------
# Save data
# ------------------------------
np.savez(NPZ_SAVE_NAME, p=array_p, q=array_q, a=array_a, sigma_T=sigma_T)
print(f"Saved {NPZ_SAVE_NAME}", flush=True)
