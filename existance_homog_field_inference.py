# ---------------------
# Imports
# ---------------------
import os
os.environ["KERAS_BACKEND"] = "jax"
import bayesflow as bf
import keras
import numpy as np
import matplotlib
matplotlib.use("Agg")   # no display in slurm
import matplotlib.pyplot as plt



# ---------------------
# Auxiliary functions
# ---------------------
def read_parameters():
    with open('existance_homog_field_inference_config.txt') as f:
        return dict(line.strip().split('=') for line in f if line.strip())


def load_npz(name):
    # a, dv -> (N, 1);  sigma_u -> (N, NUM_SNAPS)
    with np.load(name + '.npz') as data:
        return {'a':       data['a'][:, None],
                'dv':      data['dv'][:, None],
                'sigma_u': np.maximum(data['sigma_u'], 1e-30)}


# ------------------------------
# Load config
# ------------------------------
p = read_parameters()
NPZ_TRAINING   = p['npz_training_name']
NPZ_VALIDATION = p['npz_validation_name']
NPZ_TEST       = p['npz_test_name']
NUM_EPOCHS     = int(p['num_epochs'])
GLOBAL_SEED    = int(p['global_seed'])
MODEL_NAME     = p['saved_model_name']
SIGMA_PATTERN  = float(p['sigma_pattern'])   # sigma_u(T) above this: saturated pattern
SIGMA_HOMOG    = float(p['sigma_homog'])     # sigma_u(T) below this: back to the homogeneous state (numerical floor)
rng = np.random.default_rng(GLOBAL_SEED)

NUM_PLOT = 20
NUM_GRID = 10_000
NUM_SAMPLES_GRID = 100
A_MIN, A_MAX = 0.1, 1.0
DV_MIN, DV_MAX = 10.0, 70.0

CLASSES      = (1, 0, -1)
CLASS_NAMES  = {1: 'pattern', 0: 'homogeneous', -1: 'not converged'}
CLASS_COLORS = {1: 'tab:green', 0: 'tab:red', -1: 'tab:orange'}


# ---------------------
# Final-state classification
# ---------------------
# The final state is read from sigma_u(T) alone, so it does not depend on the initial condition:
# a homogeneous state decays to the numerical floor (~1e-13) and a pattern saturates at an amplitude
# set by (a, dv). Values in between mean the system is still evolving at T_max (close to the threshold).

def classify(sigma_T):
    # 1 = pattern, 0 = homogeneous, -1 = not converged at T_max
    return np.where(sigma_T > SIGMA_PATTERN, 1, np.where(sigma_T < SIGMA_HOMOG, 0, -1))

def class_probabilities(post_T):
    # post_T: (N, num_samples) posterior samples of sigma_u(T) -> (N, 3) probabilities of (pattern, homogeneous, not converged)
    c = classify(post_T)
    return np.stack([(c == k).mean(axis=1) for k in CLASSES], axis=1)

def predicted_class(post_T):
    return np.array(CLASSES)[np.argmax(class_probabilities(post_T), axis=1)]

def turing_threshold(a):
    return (3 + 2*np.sqrt(2)) / a

def plot_phase_diagram(a, dv, classes, title, fname, ms):
    fig, ax = plt.subplots(figsize=(6.5, 4.8), dpi=150)
    for k in (0, -1, 1):
        sel = classes == k
        ax.scatter(a[sel], dv[sel], s=ms, color=CLASS_COLORS[k], edgecolor="white", lw=0.3,
                   label=f"{CLASS_NAMES[k]} ({sel.sum()})")
    a_curve = np.linspace(A_MIN, A_MAX, 400)
    ax.plot(a_curve, turing_threshold(a_curve), color="k", lw=2, label=r"$D_v = (3+2\sqrt{2})/a$")
    ax.set_xlim(A_MIN, A_MAX)
    ax.set_ylim(DV_MIN, DV_MAX)
    ax.set_xlabel(r"$a$")
    ax.set_ylabel(r"$D_v$")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=8,
              frameon=False, markerscale=max(1, 20/ms))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(fname)
    plt.close(fig)

def evaluate(name, data, post):
    # Final-state classification of the simulations of one set: network vs truth
    true_c = classify(data['sigma_u'][:, -1])
    pred_c = predicted_class(post[..., -1])
    print(f'\n[{name}] final-state classification of {len(true_c)} simulations: '
          f'accuracy = {np.mean(true_c == pred_c):.3f}')
    print('  true \\ predicted ' + ''.join(f'{CLASS_NAMES[k]:>16}' for k in CLASSES))
    for t in CLASSES:
        print(f'  {CLASS_NAMES[t]:>16} ' + ''.join(f'{np.sum((true_c == t) & (pred_c == k)):>16d}' for k in CLASSES))
    wrong = np.where(true_c != pred_c)[0]
    if len(wrong):
        print(f'  Misclassified ({len(wrong)}):')
    for i in wrong:
        a_i, dv_i = data['a'][i, 0], data['dv'][i, 0]
        print(f'    a={a_i:.3f}  dv={dv_i:5.1f}  dv-threshold={dv_i - turing_threshold(a_i):+6.1f}  '
              f'sigma(T): true={data["sigma_u"][i, -1]:.1e}  predicted median={np.median(post[i, :, -1]):.1e}  '
              f'true={CLASS_NAMES[true_c[i]]}  predicted={CLASS_NAMES[pred_c[i]]}')




# ---------------------
# Adapter
# ---------------------

adapter = (
    bf.adapters.Adapter()
    .convert_dtype("float64", "float32")
    .log("sigma_u")
    .concatenate(["sigma_u"], into="inference_variables")
    .concatenate(["a", "dv"], into="inference_conditions")
    )




# ---------------------
# Networks
# ---------------------
# No summary network: the conditions are just two scalars (a, dv).
flow_matching = bf.networks.FlowMatching()


# ---------------------
# Workflow
# ---------------------

workflow = bf.BasicWorkflow(
    adapter=adapter,
    inference_network=flow_matching,
    standardize=["inference_variables", "inference_conditions"],
)




# ---------------------
# Load data
# ---------------------
train_data = load_npz(NPZ_TRAINING)
valid_data = load_npz(NPZ_VALIDATION)
test_data  = load_npz(NPZ_TEST)

NUM_SNAPS = test_data['sigma_u'].shape[1]
t_norm = np.linspace(0, 1, NUM_SNAPS)   # t / T_max




# ---------------------
# Train
# ---------------------

if MODEL_NAME == 'None':
    history = workflow.fit_offline(
        data=train_data,
        epochs=NUM_EPOCHS,
        batch_size=64,
        validation_data=valid_data,
        )



# ---------------------
# Save training
# ---------------------

if MODEL_NAME == 'None':
    workflow.estimator.save('existance_homog_field_inference_model.keras')
else:
    workflow.load_estimator(MODEL_NAME + '.keras')




# ---------------------
# Simulated data: histogram of sigma_u(T) and true phase diagram
# ---------------------
# Used to check that the thresholds fall in the gap between homogeneous and patterned final states.
all_data = [train_data, valid_data, test_data]
a_all       = np.concatenate([d['a'][:, 0] for d in all_data])
dv_all      = np.concatenate([d['dv'][:, 0] for d in all_data])
sigma_T_all = np.concatenate([d['sigma_u'][:, -1] for d in all_data])

fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=150)
ax.hist(np.log10(sigma_T_all), bins=60, color="C0")
ax.axvline(np.log10(SIGMA_HOMOG),   color="tab:red",   ls="--", label=rf"sigma_homog = {SIGMA_HOMOG:.0e}")
ax.axvline(np.log10(SIGMA_PATTERN), color="tab:green", ls="--", label=rf"sigma_pattern = {SIGMA_PATTERN:.0e}")
ax.set_xlabel(r"$\log_{10}\, \sigma_u(T)$")
ax.set_ylabel("simulations")
ax.set_title(rf"Final $\sigma_u$ of all {len(sigma_T_all)} simulations")
ax.legend(frameon=False, fontsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig('existance_homog_field_inference_sigma_T_histogram.png')
plt.close(fig)

classes_all = classify(sigma_T_all)
print('Simulated final states: ' + ', '.join(f'{CLASS_NAMES[k]} = {np.sum(classes_all == k)}' for k in CLASSES))
plot_phase_diagram(a_all, dv_all, classes_all,
                   title=rf"Simulations ({len(a_all)})",
                   fname='existance_homog_field_inference_phase_simulations.png', ms=10)




# ---------------------
# Diagnostics of the sigma_u(t) emulator
# ---------------------

# Posterior samples of sigma_u(t) given (a, dv). Sampled once, in batches (memory),
# and reused for all diagnostics.
samples = workflow.sample(conditions={'a': test_data['a'], 'dv': test_data['dv']},
                          num_samples=1000, batch_size=32)

variable_names = [rf"$\sigma_u(t_{{{k}}})$" for k in range(NUM_SNAPS)]

figures = workflow.plot_default_diagnostics(test_data=test_data, samples=samples,
                                            variable_names=variable_names)
for name, fig in figures.items():
    fig.savefig(f'existance_homog_field_inference_{name}.png', dpi=150)

metrics = workflow.compute_default_diagnostics(test_data=test_data, samples=samples,
                                               variable_names=variable_names)
print(metrics)

post = np.asarray(samples['sigma_u'])          # (N_test, num_samples, NUM_SNAPS)
true = test_data['sigma_u']                    # (N_test, NUM_SNAPS)

# Reduced chi2 per time point (in log sigma, where the flow works)
log_post = np.log(post)
chi2 = np.mean(((np.median(log_post, axis=1) - np.log(true)) / log_post.std(axis=1))**2, axis=0)
for k in range(NUM_SNAPS):
    print(f't/T = {t_norm[k]:.1f}: reduced chi2 = {chi2[k]:.3f}')




# ---------------------
# Plot: true vs inferred sigma_u(t) for NUM_PLOT random test simulations (log scale)
# ---------------------
idx_plot = rng.choice(len(true), size=min(NUM_PLOT, len(true)), replace=False)

med  = np.median(post, axis=1)
lo90 = np.quantile(post, 0.05, axis=1)
hi90 = np.quantile(post, 0.95, axis=1)

ncols = 5
nrows = int(np.ceil(len(idx_plot) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(3.2*ncols, 2.6*nrows), dpi=150,
                         sharex=True, squeeze=False)

for ax, i in zip(axes.flat, idx_plot):
    ax.fill_between(t_norm, lo90[i], hi90[i], color="C0", alpha=0.25, lw=0, label="90% posterior")
    ax.plot(t_norm, med[i], color="C0", lw=1.5, label="posterior median")
    ax.plot(t_norm, true[i], color="k", lw=0, marker="o", ms=3, label="true")
    ax.axhline(SIGMA_PATTERN, color="tab:green", ls=":", lw=1)
    ax.axhline(SIGMA_HOMOG,   color="tab:red",   ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_title(rf"$a={test_data['a'][i,0]:.2f},\ D_v={test_data['dv'][i,0]:.1f}$", fontsize=9)
    ax.grid(alpha=0.3, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

for ax in axes.flat[len(idx_plot):]:
    ax.set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel(r"$t / T_{max}$")
for ax in axes[:, 0]:
    ax.set_ylabel(r"$\sigma_u$")

handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig('existance_homog_field_inference_sigma_true_vs_inferred.png')
plt.close(fig)




# ---------------------
# Final-state classification: network vs truth (validation and test)
# ---------------------
samples_valid = workflow.sample(conditions={'a': valid_data['a'], 'dv': valid_data['dv']},
                                num_samples=1000, batch_size=32)
post_valid = np.asarray(samples_valid['sigma_u'])

evaluate('validation', valid_data, post_valid)
evaluate('test', test_data, post)




# ---------------------
# Phase diagram predicted by the network
# ---------------------
# Each pair is classified with its NUM_SAMPLES_GRID posterior samples of sigma_u(T): most likely final state.
a_grid  = rng.uniform(A_MIN,  A_MAX,  size=(NUM_GRID, 1))
dv_grid = rng.uniform(DV_MIN, DV_MAX, size=(NUM_GRID, 1))

samples_grid = workflow.sample(conditions={'a': a_grid, 'dv': dv_grid},
                               num_samples=NUM_SAMPLES_GRID, batch_size=256)
post_grid = np.asarray(samples_grid['sigma_u'])            # (NUM_GRID, NUM_SAMPLES_GRID, NUM_SNAPS)
probs_grid = class_probabilities(post_grid[..., -1])       # (NUM_GRID, 3): pattern, homogeneous, not converged
class_grid = np.array(CLASSES)[np.argmax(probs_grid, axis=1)]

np.savez('existance_homog_field_inference_grid.npz', a=a_grid[:, 0], dv=dv_grid[:, 0],
         sigma_u_median=np.median(post_grid, axis=1),
         p_pattern=probs_grid[:, 0], p_homogeneous=probs_grid[:, 1], p_not_converged=probs_grid[:, 2])

plot_phase_diagram(a_grid[:, 0], dv_grid[:, 0], class_grid,
                   title=rf"Network prediction ({NUM_GRID} random pairs)",
                   fname='existance_homog_field_inference_phase_network.png', ms=6)

# Probability of a pattern, to see where the network is unsure
fig, ax = plt.subplots(figsize=(6.5, 4.8), dpi=150)
sc = ax.scatter(a_grid[:, 0], dv_grid[:, 0], c=probs_grid[:, 0], s=6, cmap="RdYlGn", vmin=0, vmax=1)
a_curve = np.linspace(A_MIN, A_MAX, 400)
ax.plot(a_curve, turing_threshold(a_curve), color="k", lw=2, label=r"$D_v = (3+2\sqrt{2})/a$")
fig.colorbar(sc, ax=ax, label="P(pattern)")
ax.set_xlim(A_MIN, A_MAX)
ax.set_ylim(DV_MIN, DV_MAX)
ax.set_xlabel(r"$a$")
ax.set_ylabel(r"$D_v$")
ax.set_title(rf"Network probability of a pattern ({NUM_GRID} random pairs)")
ax.legend(frameon=False, fontsize=8, loc="upper right")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig('existance_homog_field_inference_phase_network_probability.png')
plt.close(fig)
