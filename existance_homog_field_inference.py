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
rng = np.random.default_rng(GLOBAL_SEED)

NUM_PLOT = 20
NUM_SCATTER_TEST = 100
NUM_GRID = 10_000
NUM_SAMPLES_GRID = 100
A_MIN, A_MAX = 0.1, 1.0
DV_MIN, DV_MAX = 10.0, 70.0


def is_growing(sigma):
    diffs = np.diff(sigma[..., 1:], axis=-1)
    return (diffs > 0).sum(axis=-1) > diffs.shape[-1] / 2

def plot_phase_diagram(a, dv, growing, title, fname, ms):
    fig, ax = plt.subplots(figsize=(6.5, 4.8), dpi=150)
    ax.scatter(a[~growing], dv[~growing], s=ms, color="tab:red", edgecolor="white", lw=0.3,
               label=rf"decreasing $\sigma_u$ ({(~growing).sum()})")
    ax.scatter(a[growing], dv[growing], s=ms, color="tab:green", edgecolor="white", lw=0.3,
               label=rf"increasing $\sigma_u$ ({growing.sum()})")
    a_curve = np.linspace(A_MIN, A_MAX, 400)
    ax.plot(a_curve, (3 + 2*np.sqrt(2)) / a_curve, color="k", lw=2,
            label=r"$D_v = (3+2\sqrt{2})/a$")
    ax.set_xlim(A_MIN, A_MAX)
    ax.set_ylim(DV_MIN, DV_MAX)
    ax.set_xlabel(r"$a$")
    ax.set_ylabel(r"$D_v$")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8,
              frameon=False, markerscale=max(1, 20/ms))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(fname)
    plt.close(fig)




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
if MODEL_NAME == 'None':
    train_data = load_npz(NPZ_TRAINING)
    valid_data = load_npz(NPZ_VALIDATION)
test_data = load_npz(NPZ_TEST)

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
# Diagnostics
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
# Plot: true vs inferred sigma_u(t) for NUM_PLOT random test simulations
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



# ---------------------
# Phase diagram
# ---------------------
# Each pair is classified with its NUM_SAMPLES_GRID posterior curves: green if most of them grow.
a_grid  = rng.uniform(A_MIN,  A_MAX,  size=(NUM_GRID, 1))
dv_grid = rng.uniform(DV_MIN, DV_MAX, size=(NUM_GRID, 1))

samples_grid = workflow.sample(conditions={'a': a_grid, 'dv': dv_grid},
                               num_samples=NUM_SAMPLES_GRID, batch_size=256)
post_grid = np.asarray(samples_grid['sigma_u'])            # (NUM_GRID, NUM_SAMPLES_GRID, NUM_SNAPS)
p_growing = is_growing(post_grid).mean(axis=1)              # fraction of growing posterior curves

np.savez('existance_homog_field_inference_grid.npz', a=a_grid[:, 0], dv=dv_grid[:, 0],
         sigma_u_median=np.median(post_grid, axis=1), p_growing=p_growing)

plot_phase_diagram(a_grid[:, 0], dv_grid[:, 0], p_growing > 0.5,
                   title=rf"Network prediction ({NUM_GRID} random pairs)",
                   fname='existance_homog_field_inference_phase_network.png', ms=6)