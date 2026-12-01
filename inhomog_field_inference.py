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
    with open('inhomog_field_inference_config.txt') as f:
        return dict(line.strip().split('=') for line in f)

def to_dict(u_end, a_params, dv_params):
    # a_params, dv_params: (N, 6) = [amp, x0, y0, sigma_1, sigma_2, theta]. The center is common to a and dv
    return {'u_end': u_end[..., None],
            'a0': a_params[:, 0:1], 'x0': a_params[:, 1:2], 'y0': a_params[:, 2:3],
            'sigma_a1': a_params[:, 3:4], 'sigma_a2': a_params[:, 4:5], 'theta_a': a_params[:, 5:6],
            'dv0': dv_params[:, 0:1],
            'sigma_dv1': dv_params[:, 3:4], 'sigma_dv2': dv_params[:, 4:5], 'theta_dv': dv_params[:, 5:6]}

PARAM_NAMES = ['a0', 'dv0', 'x0', 'y0', 'sigma_a1', 'sigma_a2', 'theta_a', 'sigma_dv1', 'sigma_dv2', 'theta_dv']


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
    # Bounds slightly wider than the priors of inhomog_field_simulator_config.txt
    .constrain('a0', lower = 0.09, upper = 1.01)
    .constrain('dv0', lower = 9.9, upper = 70.1)
    .constrain('x0', lower = -1.0, upper = LENGTH + 1.0)
    .constrain('y0', lower = -1.0, upper = LENGTH + 1.0)
    .constrain('sigma_a1', lower = 19.9, upper = 80.1)
    .constrain('sigma_a2', lower = 19.9, upper = 80.1)
    .constrain('sigma_dv1', lower = 19.9, upper = 80.1)
    .constrain('sigma_dv2', lower = 19.9, upper = 80.1)
    .constrain('theta_a', lower = -0.01, upper = np.pi/2 + 0.01)
    .constrain('theta_dv', lower = -0.01, upper = np.pi/2 + 0.01)
    .concatenate(PARAM_NAMES, into="inference_variables")
    .concatenate(["u_end"], into="summary_variables")
    )




# ---------------------
# Networks
# ---------------------

convolutional_network = bf.networks.summary.ConvolutionalNetwork(
    summary_dim=256,
    widths=(32, 64, 64, 64),
    pool_head="flatten"          # keeps where each feature is: needed for x0, y0, widths and angles
)
flow_matching = bf.networks.FlowMatching()


# ---------------------
# Workflow
# ---------------------

workflow = bf.BasicWorkflow(
    adapter=adapter,
    summary_network=convolutional_network,
    inference_network=flow_matching,
    checkpoint_filepath='.',
    checkpoint_name='inhomog_field_inference_model',
    save_best_only=True,         # keeps the epoch with the lowest validation loss
)




# ---------------------
# Load data
# ---------------------
if MODEL_NAME == 'None':
    with np.load(NPZ_TRAINING+'.npz') as data:
        u_end_train_unproc = data['u_end']
        a_train_unproc = data['a_params']
        dv_train_unproc = data['dv_params']

    with np.load(NPZ_VALIDATION+'.npz') as data:
        u_end_valid_unproc = data['u_end']
        a_valid_unproc = data['a_params']
        dv_valid_unproc = data['dv_params']

with np.load(NPZ_TEST +'.npz') as data:
    u_end_test_unproc = data['u_end']
    a_test_unproc = data['a_params']
    dv_test_unproc = data['dv_params']


            # Process data bc bayesflow is special
if MODEL_NAME == 'None':
    train_data = to_dict(u_end_train_unproc, a_train_unproc, dv_train_unproc)
    valid_data = to_dict(u_end_valid_unproc, a_valid_unproc, dv_valid_unproc)
test_data = to_dict(u_end_test_unproc, a_test_unproc, dv_test_unproc)


# ---------------------
# Train
# ---------------------


if MODEL_NAME == 'None':
    history = workflow.fit_offline(
        data=train_data,
        epochs=NUM_EPOCHS,
        batch_size=64,
        validation_data=valid_data
        )



# ---------------------
# Save training
# ---------------------

if MODEL_NAME == 'None':
    # The checkpoint holds the epoch with the lowest validation loss, not the last one
    val_loss = history.history['val_loss']
    best = int(np.argmin(val_loss))
    print(f'Best epoch: {best + 1} of {NUM_EPOCHS} (val_loss = {val_loss[best]:.4g}, last = {val_loss[-1]:.4g})', flush=True)
    workflow.load_estimator()
else:
    workflow.load_estimator(MODEL_NAME + '.keras')



# ---------------------
# Diagnostics
# ---------------------

# Recovery (posterior median as point estimate), calibration and z-score/contraction
figures = workflow.plot_default_diagnostics(test_data=test_data, num_samples=1000)
for name, fig in figures.items():
    fig.savefig(f'inhomog_field_inference_{name}.png', dpi=150)

metrics = workflow.compute_default_diagnostics(test_data=test_data, num_samples=1000)
print(metrics.to_string())

#chi2
samples = workflow.sample(conditions={'u_end': test_data['u_end']}, num_samples=1000)
for name, true in [(name, test_data[name]) for name in PARAM_NAMES]:
    post = np.asarray(samples[name]).reshape(len(true), -1)    # (N_test, num_samples)
    chi2 = np.mean(((np.median(post, axis=1) - true[:, 0]) / post.std(axis=1))**2)
    print(f'{name}: reduced chi2 = {chi2:.3f}')
