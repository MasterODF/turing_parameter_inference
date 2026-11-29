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
    with open('homog_field_simulator_config.txt') as f:
        return dict(line.strip().split('=') for line in f)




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
    return u_new, v_new


@njit(parallel=True)
def run_simulations(length, array_a, array_dv, max_time, seeds):
    num_simuls = len(array_a)
    u_end_states = np.empty(shape = (num_simuls, length, length))
    v_end_states = np.empty(shape = (num_simuls, length, length))

    for idx_simul in prange(num_simuls):
        u_end_states[idx_simul], v_end_states[idx_simul] = simulate(length, array_a[idx_simul], array_dv[idx_simul], max_time,
                seeds[idx_simul])
    return u_end_states, v_end_states




# ------------------------------
# Read parameters of simulation
# ------------------------------
p = read_parameters()
LENGTH        = int(p['length'])
A_MIN         = float(p['a_min'])
A_MAX         = float(p['a_max'])
DV_MAX        = float(p['dv_max'])
T_MAX         = float(p['t_max'])
NUM_SIMULS    = int(p['num_simuls'])
NPZ_SAVE_NAME = p['npz_save_name']
GLOBAL_SEED = int(p['global_seed'])











# ------------------------------
# Sample parameters from uniform prior
# ------------------------------

global_rng = np.random.default_rng(seed = GLOBAL_SEED)

array_a = global_rng.uniform(low = A_MIN, high = A_MAX, size = NUM_SIMULS)
array_dv = np.array([ global_rng.uniform(low = min((3+2*np.sqrt(2))/a, DV_MAX), high = DV_MAX) 
                      for a in array_a ])
array_local_seeds = global_rng.integers(low = 1, high = 10_000_000, size = NUM_SIMULS)







# ------------------------------
# Parallel simulations
# ------------------------------

u_end, v_end = run_simulations(LENGTH, array_a, array_dv, T_MAX, array_local_seeds)







# ------------------------------
# Save data
# ------------------------------
np.savez(NPZ_SAVE_NAME, u_end=u_end, a=array_a, dv=array_dv)