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
    with open('homog_field_inference_config.txt') as f:
        return dict(line.strip().split('=') for line in f)

def augment(batch):
    out = np.empty_like(batch)
    L = batch.shape[1]
    for k in range(batch.shape[0]):
        img = batch[k]
        sx, sy = rng.integers(0, L, size=2)
        img = np.roll(img, shift=(sx, sy), axis=(0, 1))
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
    .rename("u_end", into="summary_variables")
    )




# ---------------------
# Networks
# ---------------------

convolutional_network = bf.networks.summary.ConvolutionalNetwork()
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
    u_end_train = u_end_train_unproc[..., None]
    a_train = a_train_unproc[:, None]
    dv_train = dv_train_unproc[:,None]
    u_end_valid = u_end_valid_unproc[..., None]
    a_valid = a_valid_unproc[:, None]
    dv_valid = dv_valid_unproc[:,None]
u_end_test = u_end_test_unproc[..., None]
a_test = a_test_unproc[:, None]
dv_test = dv_test_unproc[:,None]


# ---------------------
# Train
# ---------------------


if MODEL_NAME == 'None':
    history = workflow.fit_offline(
        data={'u_end': u_end_train, 'a': a_train, 'dv': dv_train},
        epochs=NUM_EPOCHS,
        batch_size=64,
        validation_data={'u_end': u_end_valid, 'a': a_valid, 'dv': dv_valid},
        augmentations = {"u_end": augment}
        )



# ---------------------
# Save training
# ---------------------

if MODEL_NAME == 'None':
    workflow.approximator.save('homog_field_inference_model.keras')
else:
    workflow.approximator = keras.saving.load_model(MODEL_NAME + '.keras')



# ---------------------
# Diagnostics
# ---------------------

test_data = {'u_end': u_end_test, 'a': a_test, 'dv': dv_test}

# Recovery (posterior median as point estimate), calibration and z-score/contraction
figures = workflow.plot_default_diagnostics(test_data=test_data, num_samples=1000)
for name, fig in figures.items():
    fig.savefig(f'homog_field_inference_{name}.png', dpi=150)

metrics = workflow.compute_default_diagnostics(test_data=test_data, num_samples=1000)
print(metrics)

#chi2
samples = workflow.sample(conditions={'u_end': u_end_test}, num_samples=1000)
for name, true in [('a', a_test), ('dv', dv_test)]:
    post = np.asarray(samples[name]).reshape(len(true), -1)    # (N_test, num_samples)
    chi2 = np.mean(((np.median(post, axis=1) - true[:, 0]) / post.std(axis=1))**2)
    print(f'{name}: reduced chi2 = {chi2:.3f}')
