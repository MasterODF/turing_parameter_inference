# ---------------------
# Imports
# ---------------------
import os
os.environ["KERAS_BACKEND"] = "jax"
import bayesflow as bf
import keras
import numpy as np
import matplotlib.pyplot as plt



# ---------------------
# Auxiliary functions
# ---------------------
def read_parameters():
    with open('homog_field_inference_windows_config.txt') as f:
        return dict(line.strip().split('=') for line in f)

def to_windows(u, w):
    # (N, L, L) -> (N * (L/w)², w, w): non-overlapping tiles, ordered by simulation
    N, L = u.shape[0], u.shape[1]
    n = L // w
    return u.reshape(N, n, w, n, w).transpose(0, 1, 3, 2, 4).reshape(-1, w, w)

def augment(batch):
    out = np.empty_like(batch)
    for k in range(batch.shape[0]):
        img = batch[k]
        img = np.rot90(img, k=rng.integers(4), axes=(0, 1))
        if rng.random() < 0.5:
            img = np.flip(img, axis=0)
        out[k] = img
    return out


# ------------------------------
# Load config
# ------------------------------
p = read_parameters()
LENGTH        = int(p['length'])
NPZ_TRAINING = p['npz_training_name']
NPZ_VALIDATION = p['npz_validation_name']
NPZ_TEST = p['npz_test_name']
NUM_EPOCHS = int(p['num_epochs'])
GLOBAL_SEED = int(p['global_seed'])
MODEL_NAME = p['saved_model_name']
WINDOW_SIZE = int(p['window_size'])
NUM_WINDOWS = (LENGTH // WINDOW_SIZE)**2
rng = np.random.default_rng(GLOBAL_SEED)






# ---------------------
# Adapter
# ---------------------

adapter = (
    bf.adapters.Adapter()
    .convert_dtype("float64", "float32")
    .constrain('a', lower = 0.09, upper = 1.01)
    .constrain('dv', lower = 5, upper = 71.0)
    .concatenate(["a", "dv"], into="inference_variables")
    .concatenate(["u_end"], into="summary_variables")
    )




# ---------------------
# Networks
# ---------------------

convolutional_network = bf.networks.summary.ConvolutionalNetwork(downsample_stage=WINDOW_SIZE > 4)   # tiny windows cannot be halved
flow_matching = bf.networks.FlowMatching()


# ---------------------
# Workflow
# ---------------------

workflow = bf.BasicWorkflow(
    adapter=adapter,
    summary_network=convolutional_network,
    inference_network=flow_matching
)




# ---------------------
# Load data
# ---------------------
if MODEL_NAME == 'None':
    with np.load(NPZ_TRAINING+'.npz') as data:
        u_end_train_unproc = data['u_end']
        a_train_unproc = data['a']
        dv_train_unproc = data['dv']

    with np.load(NPZ_VALIDATION+'.npz') as data:
        u_end_valid_unproc = data['u_end']
        a_valid_unproc = data['a']
        dv_valid_unproc = data['dv']

with np.load(NPZ_TEST +'.npz') as data:
    u_end_test_unproc = data['u_end']
    a_test_unproc = data['a']
    dv_test_unproc = data['dv']


            # Process data bc bayesflow is special
if MODEL_NAME == 'None':
    u_end_train = to_windows(u_end_train_unproc, WINDOW_SIZE)[..., None]
    a_train = np.repeat(a_train_unproc, NUM_WINDOWS)[:, None]
    dv_train = np.repeat(dv_train_unproc, NUM_WINDOWS)[:,None]
    u_end_valid = to_windows(u_end_valid_unproc, WINDOW_SIZE)[..., None]
    a_valid = np.repeat(a_valid_unproc, NUM_WINDOWS)[:, None]
    dv_valid = np.repeat(dv_valid_unproc, NUM_WINDOWS)[:,None]
u_end_test = to_windows(u_end_test_unproc, WINDOW_SIZE)[..., None]
a_test = np.repeat(a_test_unproc, NUM_WINDOWS)[:, None]
dv_test = np.repeat(dv_test_unproc, NUM_WINDOWS)[:,None]


# ---------------------
# Train
# ---------------------


if MODEL_NAME == 'None':
    history = workflow.fit_offline(
        data={'u_end': u_end_train, 'a': a_train, 'dv': dv_train},
        epochs=NUM_EPOCHS,
        batch_size=max(64, len(u_end_train) // 1000),   # about 1000 steps per epoch for small windows
        validation_data={'u_end': u_end_valid, 'a': a_valid, 'dv': dv_valid},
        augmentations = {"u_end": augment}
        )



# ---------------------
# Save training
# ---------------------

if MODEL_NAME == 'None':
    workflow.estimator.save(f'homog_field_inference_windows_w{WINDOW_SIZE}_model.keras')
else:
    workflow.load_estimator(MODEL_NAME + '.keras')



# ---------------------
# Diagnostics
# ---------------------

# Diagnostics on at most 6400 test windows (random subset), so small windows do not take hours
N_DIAG = min(len(u_end_test), 6400)
idx_diag = np.random.default_rng(GLOBAL_SEED).choice(len(u_end_test), N_DIAG, replace=False)
u_end_test, a_test, dv_test = u_end_test[idx_diag], a_test[idx_diag], dv_test[idx_diag]

def sample_in_batches(u_end, num_samples, batch_size=200):
    # Sample a few windows at a time so the GPU memory does not blow up
    chunks = [workflow.sample(conditions={'u_end': u_end[i:i + batch_size]}, num_samples=num_samples)
              for i in range(0, len(u_end), batch_size)]
    return {key: np.concatenate([np.asarray(c[key]) for c in chunks], axis=0) for key in chunks[0]}

samples = sample_in_batches(u_end_test, 1000)

test_data = {'u_end': u_end_test, 'a': a_test, 'dv': dv_test}

figures = workflow.plot_default_diagnostics(test_data=test_data, samples=samples)
for name, fig in figures.items():
    fig.savefig(f'homog_field_inference_windows_w{WINDOW_SIZE}_{name}.png', dpi=150)

metrics = workflow.compute_default_diagnostics(test_data=test_data, samples=samples)
print(metrics)

#chi2
for name, true in [('a', a_test), ('dv', dv_test)]:
    post = np.asarray(samples[name]).reshape(len(true), -1)    # (N_test, num_samples)
    chi2 = np.mean(((np.median(post, axis=1) - true[:, 0]) / post.std(axis=1))**2)
    print(f'{name}: reduced chi2 = {chi2:.3f}')
