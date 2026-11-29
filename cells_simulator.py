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
    with open('cells_field_simulator_config.txt') as f:
        return dict(line.strip().split('=') for line in f)




def generate_fields(rng, length, min_size, a_min, a_max, dv_max, p_split=0.5):
    a_field  = np.empty((length, length))
    dv_field = np.empty((length, length))

    def fill(row, col, size):
        if size > min_size and (size == length or rng.random() < p_split):
            half = size // 2
            for dr in (0, half):
                for dc in (0, half):
                    fill(row + dr, col + dc, half)
        else:
            a  = rng.uniform(a_min, a_max)
            dv = rng.uniform(min((3 + 2*np.sqrt(2)) / a, dv_max), dv_max)
            a_field[row:row+size, col:col+size]  = a
            dv_field[row:row+size, col:col+size] = dv

    fill(0, 0, length)
    return a_field, dv_field




@njit
def laplacian(state):
    L = state.shape[0]
    out = np.empty(shape=(L,L))
    for i in range(L):
        for j in range(L):
            out[i,j] = state[(i+1)%L, j] + state[i-1, j] + state[i, (j+1)%L] + state[i, j-1] - 4*state[i,j]
    return out


@njit
def face_coefficients(dv_field):
    L = dv_field.shape[0]
    Dx = np.empty((L, L))
    Dy = np.empty((L, L))
    for i in range(L):
        for j in range(L):
            Dx[i,j] = 2*dv_field[i,j]*dv_field[(i+1)%L,j] / (dv_field[i,j] + dv_field[(i+1)%L,j])
            Dy[i,j] = 2*dv_field[i,j]*dv_field[i,(j+1)%L] / (dv_field[i,j] + dv_field[i,(j+1)%L])
    return Dx, Dy


@njit
def diffusion_term(Dx, Dy, v):
    L = v.shape[0]
    out = np.empty((L, L))
    for i in range(L):
        for j in range(L):
            out[i,j] = (Dx[i,j]   * (v[(i+1)%L,j] - v[i,j])
                      - Dx[i-1,j] * (v[i,j] - v[i-1,j])
                      + Dy[i,j]   * (v[i,(j+1)%L] - v[i,j])
                      - Dy[i,j-1] * (v[i,j] - v[i,j-1]))
    return out


@njit
def simulate(length, a_field, dv_field, max_time, local_seed):
    np.random.seed(local_seed)

    delta_time = min(0.01, 0.1/np.max(dv_field))
    num_iters = int(max_time/delta_time)

    u_old = 2 + np.random.uniform(low = -1.0, high = 1.0, size = (length, length))
    v_old = 2 + np.random.uniform(low = -1.0, high = 1.0, size = (length, length))

    Dx, Dy = face_coefficients(dv_field)

    for _ in range(num_iters):
        lap_u = laplacian(u_old)

        u_new = u_old + delta_time*( a_field * ( u_old + v_old - 4) - 0.5 * (u_old - 2)**3 + lap_u )
        v_new = v_old + delta_time*( 6 - (2 * u_old + v_old) + diffusion_term(Dx, Dy, v_old))

        u_old, v_old = u_new, v_new
    return u_new, v_new


@njit(parallel=True)
def run_simulations(length, a_fields, dv_fields, max_time, seeds):
    num_simuls = len(seeds)
    u_end_states = np.empty(shape = (num_simuls, length, length))
    v_end_states = np.empty(shape = (num_simuls, length, length))

    for idx_simul in prange(num_simuls):
        u_end_states[idx_simul], v_end_states[idx_simul] = simulate(length, a_fields[idx_simul], dv_fields[idx_simul],
                max_time, seeds[idx_simul])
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
GLOBAL_SEED   = int(p['global_seed'])
MIN_SIZE      = int(p['min_size'])




# ------------------------------
# Sample parameters from uniform prior
# ------------------------------

global_rng = np.random.default_rng(seed = GLOBAL_SEED)
array_local_seeds = global_rng.integers(low = 1, high = 10_000_000, size = NUM_SIMULS)

a_fields  = np.empty((NUM_SIMULS, LENGTH, LENGTH))
dv_fields = np.empty((NUM_SIMULS, LENGTH, LENGTH))
for k in range(NUM_SIMULS):
    a_fields[k], dv_fields[k] = generate_fields(global_rng, LENGTH, MIN_SIZE, A_MIN, A_MAX, DV_MAX)




# ------------------------------
# Parallel simulations
# ------------------------------

u_end, v_end = run_simulations(LENGTH, a_fields, dv_fields, T_MAX, array_local_seeds)




# ------------------------------
# Save data
# ------------------------------
np.savez(NPZ_SAVE_NAME, u_end = u_end, a_fields = a_fields, dv_fields = dv_fields)
