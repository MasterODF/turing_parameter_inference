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
    with open('complex_existance_homog_field_inference_config.txt') as f:
        return dict(line.strip().split('=') for line in f if line.strip())

def F(p, q, case):
    # Same as in complex_existance_homog_field_simulator.py: patterns form where F > 0
    if case == 1:
        return np.maximum(0.2 - np.sqrt((p - 0.3)**2 + (q - 0.6)**2), p - 0.75)
    else:
        rho = np.sqrt((p - 0.5)**2 + (q - 0.5)**2)
        return np.minimum(rho - 0.2, 0.4 - rho)

def classify(sigma_T):
    # obtain final state from sigma_u(T): 0 = homogeneous (numerical floor), 1 = not converged at T_max, 2 = pattern
    return np.digitize(sigma_T, [SIGMA_HOMOG, SIGMA_PATTERN])

def predicted_class(post):
    # predicts which class (see classify) the posterior samples belong to
    counts = np.stack([(classify(post) == k).sum(axis=1) for k in range(3)], axis=1)
    return np.argmax(counts, axis=1)

def plot_phase_diagram(p, q, classes, title, fname):
    fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=150)
    for k in range(3):
        ax.scatter(p[classes == k], q[classes == k], s=6, color=COLORS[k], label=f'{NAMES[k]} ({np.sum(classes == k)})')
    p_grid, q_grid = np.meshgrid(np.linspace(0, 1, 400), np.linspace(0, 1, 400))
    ax.contour(p_grid, q_grid, F(p_grid, q_grid, F_CASE), levels=[0], colors='k', linewidths=2)
    ax.plot([], [], color='k', lw=2, label=r'$F(p,q) = 0$')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.set_xlabel(r'$p$')
    ax.set_ylabel(r'$q$')
    ax.set_title(title)
    ax.legend(fontsize=8, loc='upper right')
    fig.savefig(fname)
    plt.close(fig)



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
SIGMA_PATTERN  = float(p['sigma_pattern'])   # sigma_u(T) above this: pattern
SIGMA_HOMOG    = float(p['sigma_homog'])     # sigma_u(T) below this: homogeneous (numerical floor)
F_CASE         = int(p['f_case'])            # 1 or 2, as in the simulator
rng = np.random.default_rng(GLOBAL_SEED)

PREFIX = f'complex_existance_homog_field_inference_case{F_CASE}'
NUM_GRID = 10_000
NAMES  = ['homogeneous', 'not converged', 'pattern']
COLORS = ['tab:red', 'tab:orange', 'tab:green']




# ---------------------
# Adapter
# ---------------------

adapter = (
    bf.adapters.Adapter()
    .convert_dtype("float64", "float32")
    .log("sigma_T")
    .concatenate(["sigma_T"], into="inference_variables")
    .concatenate(["p", "q"], into="inference_conditions")
    )




# ---------------------
# Networks
# ---------------------
# No summary of course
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
# sigma_T is floored at 1e-30 so that log(sigma_T) stays finite
with np.load(NPZ_TRAINING + '.npz') as data:
    train_data = {'p': data['p'][:, None], 'q': data['q'][:, None],
                  'sigma_T': np.maximum(data['sigma_T'], 1e-30)[:, None]}

with np.load(NPZ_VALIDATION + '.npz') as data:
    valid_data = {'p': data['p'][:, None], 'q': data['q'][:, None],
                  'sigma_T': np.maximum(data['sigma_T'], 1e-30)[:, None]}

with np.load(NPZ_TEST + '.npz') as data:
    test_data = {'p': data['p'][:, None], 'q': data['q'][:, None],
                 'sigma_T': np.maximum(data['sigma_T'], 1e-30)[:, None]}



# ---------------------
# Simulations: phase diagram
# ---------------------
p_all       = np.concatenate([d['p'][:, 0] for d in (train_data, valid_data, test_data)])
q_all       = np.concatenate([d['q'][:, 0] for d in (train_data, valid_data, test_data)])
sigma_T_all = np.concatenate([d['sigma_T'][:, 0] for d in (train_data, valid_data, test_data)])

classes_all = classify(sigma_T_all)
print('Simulated final states: ' + ', '.join(f'{NAMES[k]} = {np.sum(classes_all == k)}' for k in range(3)))
plot_phase_diagram(p_all, q_all, classes_all, f'Simulations ({len(p_all)})',
                   f'{PREFIX}_phase_simulations.png')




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
    workflow.estimator.save(f'{PREFIX}_model.keras')
else:
    workflow.load_estimator(MODEL_NAME + '.keras')




# ---------------------
# Diagnostics
# ---------------------

samples = workflow.sample(conditions={'p': test_data['p'], 'q': test_data['q']}, num_samples=1000, batch_size=32)

figures = workflow.plot_default_diagnostics(test_data=test_data, samples=samples)
for name, fig in figures.items():
    fig.savefig(f'{PREFIX}_{name}.png', dpi=150)

metrics = workflow.compute_default_diagnostics(test_data=test_data, samples=samples)
print(metrics)

#chi2 (in log sigma, where the flow works)
post = np.asarray(samples['sigma_T']).reshape(len(test_data['p']), -1)    # (N_test, num_samples)
true = test_data['sigma_T'][:, 0]
log_post = np.log(post)
chi2 = np.mean(((np.median(log_post, axis=1) - np.log(true)) / log_post.std(axis=1))**2)
print(f'log sigma_T: reduced chi2 = {chi2:.3f}')

# Recovery in log scale (the default one is in linear scale)
fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
ax.scatter(true, np.median(post, axis=1), s=10)
ax.plot([1e-16, 10], [1e-16, 10], 'k--')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'true $\sigma_u(T)$')
ax.set_ylabel(r'posterior median $\sigma_u(T)$')
fig.savefig(f'{PREFIX}_recovery_log.png')
plt.close(fig)




# ---------------------
# Final-state classification: network vs simulations
# ---------------------

samples_valid = workflow.sample(conditions={'p': valid_data['p'], 'q': valid_data['q']}, num_samples=1000, batch_size=32)
post_valid = np.asarray(samples_valid['sigma_T']).reshape(len(valid_data['p']), -1)

for name, data, post_set in [('validation', valid_data, post_valid), ('test', test_data, post)]:
    true_class = classify(data['sigma_T'][:, 0])
    pred_class = predicted_class(post_set)
    print(f'[{name}] accuracy = {np.mean(true_class == pred_class):.3f}')
    for i in np.where(true_class != pred_class)[0]:
        print(f'    p={data["p"][i, 0]:.3f}  q={data["q"][i, 0]:.3f}  sigma_T={data["sigma_T"][i, 0]:.1e}  '
              f'true={NAMES[true_class[i]]}  predicted={NAMES[pred_class[i]]}')




# ---------------------
# Phase diagram predicted by the network
# ---------------------

p_grid = rng.uniform(0.0, 1.0, size=(NUM_GRID, 1))
q_grid = rng.uniform(0.0, 1.0, size=(NUM_GRID, 1))

samples_grid = workflow.sample(conditions={'p': p_grid, 'q': q_grid}, num_samples=100, batch_size=256)
post_grid = np.asarray(samples_grid['sigma_T']).reshape(NUM_GRID, -1)

plot_phase_diagram(p_grid[:, 0], q_grid[:, 0], predicted_class(post_grid),
                   f'Network prediction ({NUM_GRID} random pairs)',
                   f'{PREFIX}_phase_network.png')
