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
plt.rcParams['pdf.fonttype'] = 42      # text stays editable in the PDF



# ---------------------
# Auxiliary functions
# ---------------------
def read_parameters():
    with open('existance_homog_field_inference_config.txt') as f:
        return dict(line.strip().split('=') for line in f if line.strip())

def classify(sigma_T):
    # obtain final state from sigma_u(T): 0 = homogeneous (numerical floor), 1 = not converged at T_max, 2 = pattern
    return np.digitize(sigma_T, [SIGMA_HOMOG, SIGMA_PATTERN])

def predicted_class(post):
    # predicts which class (see classify) the posterior samples belong to
    counts = np.stack([(classify(post) == k).sum(axis=1) for k in range(3)], axis=1)
    return np.argmax(counts, axis=1)

def plot_phase_diagram(a, dv, classes, title, fname):
    fig, ax = plt.subplots(figsize=(6.5, 4.8), dpi=150)
    for k in range(3):
        ax.scatter(a[classes == k], dv[classes == k], s=6, color=COLORS[k], label=f'{NAMES[k]} ({np.sum(classes == k)})')
    a_curve = np.linspace(A_MIN, A_MAX, 400)
    ax.plot(a_curve, (3 + 2*np.sqrt(2)) / a_curve, color='k', lw=2, label=r'$D_v = (3+2\sqrt{2})/a$')
    ax.set_xlim(A_MIN, A_MAX)
    ax.set_ylim(DV_MIN, DV_MAX)
    ax.set_xlabel(r'$a$', fontsize=20)
    ax.set_ylabel(r'$D_v$', fontsize=20)
    ax.set_title(title)
    ax.tick_params(labelsize=14)
    fig.savefig(fname, bbox_inches='tight')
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
rng = np.random.default_rng(GLOBAL_SEED)

A_MIN, A_MAX = 0.1, 1.0
DV_MIN, DV_MAX = 0.0, 70.0
NUM_GRID = 10_000
NAMES  = ['homogeneous', 'not converged', 'pattern']
COLORS = ['#CC3311', '#BBBBBB', '#0077BB']   # no pattern (vermilion), not converged (grey), pattern (blue)




# ---------------------
# Adapter
# ---------------------

adapter = (
    bf.adapters.Adapter()
    .convert_dtype("float64", "float32")
    .log("sigma_T")
    .concatenate(["sigma_T"], into="inference_variables")
    .concatenate(["a", "dv"], into="inference_conditions")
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
    train_data = {'a': data['a'][:, None], 'dv': data['dv'][:, None],
                  'sigma_T': np.maximum(data['sigma_T'], 1e-30)[:, None]}

with np.load(NPZ_VALIDATION + '.npz') as data:
    valid_data = {'a': data['a'][:, None], 'dv': data['dv'][:, None],
                  'sigma_T': np.maximum(data['sigma_T'], 1e-30)[:, None]}

with np.load(NPZ_TEST + '.npz') as data:
    test_data = {'a': data['a'][:, None], 'dv': data['dv'][:, None],
                 'sigma_T': np.maximum(data['sigma_T'], 1e-30)[:, None]}



# ---------------------
# Simulations: phase diagram
# ---------------------
a_all       = np.concatenate([d['a'][:, 0] for d in (train_data, valid_data, test_data)])
dv_all      = np.concatenate([d['dv'][:, 0] for d in (train_data, valid_data, test_data)])
sigma_T_all = np.concatenate([d['sigma_T'][:, 0] for d in (train_data, valid_data, test_data)])

classes_all = classify(sigma_T_all)
print('Simulated final states: ' + ', '.join(f'{NAMES[k]} = {np.sum(classes_all == k)}' for k in range(3)))
plot_phase_diagram(a_all, dv_all, classes_all, f'Simulations ({len(a_all)})',
                   'existance_homog_field_inference_phase_simulations.pdf')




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

samples = workflow.sample(conditions={'a': test_data['a'], 'dv': test_data['dv']}, num_samples=1000, batch_size=32)

figures = workflow.plot_default_diagnostics(test_data=test_data, samples=samples)
for name, fig in figures.items():
    fig.savefig(f'existance_homog_field_inference_{name}.pdf', dpi=150)

metrics = workflow.compute_default_diagnostics(test_data=test_data, samples=samples)
print(metrics)

#chi2 (in log sigma, where the flow works)
post = np.asarray(samples['sigma_T']).reshape(len(test_data['a']), -1)    # (N_test, num_samples)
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
fig.savefig('existance_homog_field_inference_recovery_log.pdf')
plt.close(fig)




# ---------------------
# Final-state classification: network vs simulations
# ---------------------

samples_valid = workflow.sample(conditions={'a': valid_data['a'], 'dv': valid_data['dv']}, num_samples=1000, batch_size=32)
post_valid = np.asarray(samples_valid['sigma_T']).reshape(len(valid_data['a']), -1)

for name, data, post_set in [('validation', valid_data, post_valid), ('test', test_data, post)]:
    true_class = classify(data['sigma_T'][:, 0])
    pred_class = predicted_class(post_set)
    print(f'[{name}] accuracy = {np.mean(true_class == pred_class):.3f}')
    for i in np.where(true_class != pred_class)[0]:
        print(f'    a={data["a"][i, 0]:.3f}  dv={data["dv"][i, 0]:.1f}  sigma_T={data["sigma_T"][i, 0]:.1e}  '
              f'true={NAMES[true_class[i]]}  predicted={NAMES[pred_class[i]]}')




# ---------------------
# Phase diagram predicted by the network
# ---------------------

a_grid  = rng.uniform(A_MIN,  A_MAX,  size=(NUM_GRID, 1))
dv_grid = rng.uniform(DV_MIN, DV_MAX, size=(NUM_GRID, 1))

samples_grid = workflow.sample(conditions={'a': a_grid, 'dv': dv_grid}, num_samples=100, batch_size=256)
post_grid = np.asarray(samples_grid['sigma_T']).reshape(NUM_GRID, -1)

plot_phase_diagram(a_grid[:, 0], dv_grid[:, 0], predicted_class(post_grid),
                   f'Network prediction ({NUM_GRID} random pairs)',
                   'existance_homog_field_inference_phase_network.pdf')


# ---------------------
# Network vs linear stability theory on the same NUM_GRID pairs
# ---------------------
# Turing condition: a pattern forms if Dv > (3 + 2*sqrt(2)) / a
grid_class = predicted_class(post_grid)
theory_pattern = dv_grid[:, 0] > (3 + 2*np.sqrt(2)) / a_grid[:, 0]
decided = grid_class != 1                      # pairs with a definite predicted final state
accuracy_grid = np.mean((grid_class[decided] == 2) == theory_pattern[decided])
print(f'[{NUM_GRID} pairs] accuracy vs Turing condition = {accuracy_grid:.3f} '
      f'({np.sum(~decided)} pairs predicted as not converged, left out)')

np.savetxt('existance_homog_field_inference_grid_pairs.csv', np.column_stack([a_grid[grid_class == 2, 0], dv_grid[grid_class == 2, 0]]),
           delimiter=',', header='a,Dv', comments='')
