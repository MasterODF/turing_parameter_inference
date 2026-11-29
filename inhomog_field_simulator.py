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
    with open('inhomog_field_simulator_config.txt') as f:
        return dict(line.strip().split('=') for line in f)




# Convención: x = columna j, y = fila i (lo que muestra imshow).
# theta = ángulo del eje de sigma_1 medido desde el eje x hacia el eje y, en [0, pi/2).
# campo(x,y) = amp * exp( -Δᵀ P Δ ),  P = R(theta) diag(1/sigma_1², 1/sigma_2²) R(theta)ᵀ
# Parámetros devueltos: [amp, x0, y0, sigma_1, sigma_2, theta]
def gaussian_field(rng, length, amp_min, amp_max, sigma_min, sigma_max):
    amp      = rng.uniform(amp_min, amp_max)
    x0, y0   = rng.uniform(0, length, size=2)
    s1, s2   = rng.uniform(sigma_min, sigma_max, size=2)
    theta    = rng.uniform(0, np.pi/2)

    y, x = np.mgrid[0:length, 0:length]
    dx, dy = x - x0, y - y0
    d1 =  np.cos(theta)*dx + np.sin(theta)*dy     # coordenada a lo largo del eje de sigma_1
    d2 = -np.sin(theta)*dx + np.cos(theta)*dy     # coordenada a lo largo del eje de sigma_2

    field = amp * np.exp(-(d1/s1)**2 - (d2/s2)**2)
    return field, np.array([amp, x0, y0, s1, s2, theta])


def generate_fields(rng, length, a0_min, a0_max, dv0_min, dv0_max,
                    sigma_a_min, sigma_a_max, sigma_dv_min, sigma_dv_max):
    a_field,  a_params  = gaussian_field(rng, length, a0_min,  a0_max,  sigma_a_min,  sigma_a_max)
    dv_field, dv_params = gaussian_field(rng, length, dv0_min, dv0_max, sigma_dv_min, sigma_dv_max)
    return a_field, dv_field, a_params, dv_params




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
A0_MIN        = float(p['a0_min'])
A0_MAX        = float(p['a0_max'])
DV0_MIN       = float(p['dv0_min'])
DV0_MAX       = float(p['dv0_max'])
SIGMA_A_MIN   = float(p['sigma_a_min'])
SIGMA_A_MAX   = float(p['sigma_a_max'])
SIGMA_DV_MIN  = float(p['sigma_dv_min'])
SIGMA_DV_MAX  = float(p['sigma_dv_max'])
T_MAX         = float(p['t_max'])
NUM_SIMULS    = int(p['num_simuls'])
NPZ_SAVE_NAME = p['npz_save_name']
GLOBAL_SEED   = int(p['global_seed'])



# ------------------------------
# Sample parameters from uniform prior
# ------------------------------

global_rng = np.random.default_rng(seed = GLOBAL_SEED)
array_local_seeds = global_rng.integers(low = 1, high = 10_000_000, size = NUM_SIMULS)

a_fields  = np.empty((NUM_SIMULS, LENGTH, LENGTH))
dv_fields = np.empty((NUM_SIMULS, LENGTH, LENGTH))
a_params  = np.empty((NUM_SIMULS, 6))     # [a0,  x0, y0, sigma_1, sigma_2, theta]
dv_params = np.empty((NUM_SIMULS, 6))     # [dv0, x0, y0, sigma_1, sigma_2, theta]
for k in range(NUM_SIMULS):
    a_fields[k], dv_fields[k], a_params[k], dv_params[k] = generate_fields(global_rng, LENGTH,
            A0_MIN, A0_MAX, DV0_MIN, DV0_MAX, SIGMA_A_MIN, SIGMA_A_MAX, SIGMA_DV_MIN, SIGMA_DV_MAX)




# ------------------------------
# Parallel simulations
# ------------------------------

u_end, v_end = run_simulations(LENGTH, a_fields, dv_fields, T_MAX, array_local_seeds)




# ------------------------------
# Save data
# ------------------------------
np.savez(NPZ_SAVE_NAME, u_end = u_end, a_fields = a_fields, dv_fields = dv_fields,
         a_params = a_params, dv_params = dv_params, seeds = array_local_seeds)