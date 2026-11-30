# ---------------------
# Imports
# ---------------------
import os
os.environ["KERAS_BACKEND"] = "jax"
import bayesflow as bf
import keras
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import adjusted_rand_score



# ---------------------
# Auxiliary functions
# ---------------------
def read_parameters():
    with open('cells_inference_config.txt') as f:
        return dict(line.strip().split('=') for line in f)

def to_windows(u, w):
    # (N, L, L) -> (N * (L/w)², w, w): non-overlapping tiles, ordered by simulation
    N, L = u.shape[0], u.shape[1]
    n = L // w
    return u.reshape(N, n, w, n, w).transpose(0, 1, 3, 2, 4).reshape(-1, w, w)


def to_windows_context(u, w, c):
    # (N, L, L) -> (N * (L/w)², w+2c, w+2c): each w×w tile plus c pixels of its
    # surroundings on every side (periodic domain). Same order as to_windows
    N, L = u.shape[0], u.shape[1]
    n = L // w
    padded = np.pad(u, ((0, 0), (c, c), (c, c)), mode='wrap')
    patches = np.empty((N, n, n, w + 2*c, w + 2*c), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            patches[:, i, j] = padded[:, i*w:i*w + w + 2*c, j*w:j*w + w + 2*c]
    return patches.reshape(-1, w + 2*c, w + 2*c)

def augment(batch):
    out = np.empty_like(batch)
    for k in range(batch.shape[0]):
        img = batch[k]
        img = np.rot90(img, k=rng.integers(4), axes=(0, 1))
        if rng.random() < 0.5:
            img = np.flip(img, axis=0)
        out[k] = img
    return out

def indistinguishable(x, y, level):
    # x, y = (a_samples, dv_samples). Same cell if the central `level` interval
    # of a_x - a_y AND of dv_x - dv_y both contain 0
    for sx, sy in zip(x, y):
        lo, hi = np.quantile(sx - sy, [(1 - level)/2, (1 + level)/2])
        if not (lo <= 0 <= hi):
            return False
    return True

def reconstruct(post_a, post_dv, level):
    # post_a, post_dv: (n, n, S) posterior samples of each window of one pattern.
    # Walks the quadtree bottom-up: 4 sibling regions are merged if every pair is
    # indistinguishable. A merged region is represented by the pooled samples of its windows.
    # The full grid is never merged (the simulator always splits it).
    n = post_a.shape[0]
    labels = np.empty((n, n), dtype=int)
    est_a  = np.empty((n, n))
    est_dv = np.empty((n, n))
    num_cells = [0]

    def close_cell(r, c, s, region):
        labels[r:r+s, c:c+s] = num_cells[0]
        est_a[r:r+s, c:c+s]  = np.median(region[0])
        est_dv[r:r+s, c:c+s] = np.median(region[1])
        num_cells[0] += 1

    def merge(r, c, s):
        # Returns the pooled samples if the s×s region is a single cell, None otherwise
        if s == 1:
            return post_a[r, c], post_dv[r, c]
        h = s // 2
        corners  = [(r, c), (r, c+h), (r+h, c), (r+h, c+h)]
        children = [merge(rr, cc, h) for rr, cc in corners]
        if s < n and all(ch is not None for ch in children) and \
           all(indistinguishable(children[i], children[j], level) for i in range(4) for j in range(i+1, 4)):
            return (np.concatenate([ch[0] for ch in children]),
                    np.concatenate([ch[1] for ch in children]))
        for (rr, cc), ch in zip(corners, children):
            if ch is not None:
                close_cell(rr, cc, h, ch)
        return None

    merge(0, 0, n)
    return labels, est_a, est_dv

def true_labels(a_win, dv_win):
    # a_win, dv_win: (n, n) true values per window -> cell label per window
    pairs = np.stack([a_win.ravel(), dv_win.ravel()], axis=1)
    return np.unique(pairs, axis=0, return_inverse=True)[1].reshape(a_win.shape)

def mean_ari(post_a, post_dv, a_win, dv_win, level):
    # post_*: (N, n, n, S); *_win: (N, n, n)
    return np.mean([adjusted_rand_score(true_labels(a_win[k], dv_win[k]).ravel(),
                                        reconstruct(post_a[k], post_dv[k], level)[0].ravel())
                    for k in range(len(post_a))])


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
CONTEXT = 56    # extra pixels on each side: the network sees (WINDOW_SIZE + 2*CONTEXT)² patches
NUM_WINDOWS = (LENGTH // WINDOW_SIZE)**2
N_SIDE = LENGTH // WINDOW_SIZE                          # windows per side
LEVELS = [0.5, 0.7, 0.9, 0.95, 0.99, 0.995, 0.999]      # credible levels tried in validation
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

convolutional_network = bf.networks.summary.ConvolutionalNetwork(
    summary_dim=256,
    widths=(32, 64, 64, 64),
    pool_head="flatten"          # keeps where each feature is: the network knows which part is the centre
)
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
        a_train_unproc = data['a_fields']
        dv_train_unproc = data['dv_fields']

with np.load(NPZ_VALIDATION+'.npz') as data:
    u_end_valid_unproc = data['u_end']
    a_valid_unproc = data['a_fields']
    dv_valid_unproc = data['dv_fields']

with np.load(NPZ_TEST +'.npz') as data:
    u_end_test_unproc = data['u_end']
    a_test_unproc = data['a_fields']
    dv_test_unproc = data['dv_fields']


            # Process data bc bayesflow is special
            # Each window lies inside a single cell: its (a, dv) is the value at any of its pixels
if MODEL_NAME == 'None':
    u_end_train = to_windows_context(u_end_train_unproc, WINDOW_SIZE, CONTEXT)[..., None]
    a_train = to_windows(a_train_unproc, WINDOW_SIZE)[:, 0, 0, None]
    dv_train = to_windows(dv_train_unproc, WINDOW_SIZE)[:, 0, 0, None]
u_end_valid = to_windows_context(u_end_valid_unproc, WINDOW_SIZE, CONTEXT)[..., None]
a_valid = to_windows(a_valid_unproc, WINDOW_SIZE)[:, 0, 0, None]
dv_valid = to_windows(dv_valid_unproc, WINDOW_SIZE)[:, 0, 0, None]
u_end_test = to_windows_context(u_end_test_unproc, WINDOW_SIZE, CONTEXT)[..., None]
a_test = to_windows(a_test_unproc, WINDOW_SIZE)[:, 0, 0, None]
dv_test = to_windows(dv_test_unproc, WINDOW_SIZE)[:, 0, 0, None]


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
    workflow.estimator.save(f'cells_inference_w{WINDOW_SIZE}_model.keras')
else:
    workflow.load_estimator(MODEL_NAME + '.keras')



# ---------------------
# Diagnostics
# ---------------------

test_data = {'u_end': u_end_test, 'a': a_test, 'dv': dv_test}

def sample_in_batches(u_end, num_samples, batch_size=200):
    # Sample a few windows at a time so the GPU memory does not blow up
    chunks = [workflow.sample(conditions={'u_end': u_end[i:i + batch_size]}, num_samples=num_samples)
              for i in range(0, len(u_end), batch_size)]
    return {key: np.concatenate([np.asarray(c[key]) for c in chunks], axis=0) for key in chunks[0]}

samples = sample_in_batches(u_end_test, 1000)

figures = workflow.plot_default_diagnostics(test_data=test_data, samples=samples)
for name, fig in figures.items():
    fig.savefig(f'cells_inference_w{WINDOW_SIZE}_{name}.png', dpi=150)

metrics = workflow.compute_default_diagnostics(test_data=test_data, samples=samples)
print(metrics)

#chi2
for name, true in [('a', a_test), ('dv', dv_test)]:
    post = np.asarray(samples[name]).reshape(len(true), -1)    # (N_test, num_samples)
    chi2 = np.mean(((np.median(post, axis=1) - true[:, 0]) / post.std(axis=1))**2)
    print(f'{name}: reduced chi2 = {chi2:.3f}')



# ---------------------
# Cell reconstruction
# ---------------------

# Window posteriors arranged per pattern: (N, n, n, S)
samples_valid = sample_in_batches(u_end_valid, 1000)
post_a_valid  = np.asarray(samples_valid['a']).reshape(-1, N_SIDE, N_SIDE, 1000)
post_dv_valid = np.asarray(samples_valid['dv']).reshape(-1, N_SIDE, N_SIDE, 1000)
post_a_test   = np.asarray(samples['a']).reshape(-1, N_SIDE, N_SIDE, 1000)
post_dv_test  = np.asarray(samples['dv']).reshape(-1, N_SIDE, N_SIDE, 1000)

# Tune the credible level on validation (mean adjusted Rand index of the partitions)
ari_valid = [mean_ari(post_a_valid, post_dv_valid, a_valid.reshape(-1, N_SIDE, N_SIDE),
                      dv_valid.reshape(-1, N_SIDE, N_SIDE), level) for level in LEVELS]
for level, ari in zip(LEVELS, ari_valid):
    print(f'level {level}: validation ARI = {ari:.3f}')
BEST_LEVEL = LEVELS[int(np.argmax(ari_valid))]

ari_test = mean_ari(post_a_test, post_dv_test, a_test.reshape(-1, N_SIDE, N_SIDE),
                    dv_test.reshape(-1, N_SIDE, N_SIDE), BEST_LEVEL)
print(f'best level {BEST_LEVEL}: test ARI = {ari_test:.3f}')

# Reconstructed vs real fields for every test pattern (one page per pattern)
with PdfPages(f'cells_inference_w{WINDOW_SIZE}_reconstruction.pdf') as pdf:
    for k in range(len(post_a_test)):
        _, est_a, est_dv = reconstruct(post_a_test[k], post_dv_test[k], BEST_LEVEL)
        panels = [('a reconstructed', est_a.repeat(WINDOW_SIZE, 0).repeat(WINDOW_SIZE, 1), a_test_unproc[k]),
                  ('a real',           a_test_unproc[k],                                    a_test_unproc[k]),
                  ('dv reconstructed', est_dv.repeat(WINDOW_SIZE, 0).repeat(WINDOW_SIZE, 1), dv_test_unproc[k]),
                  ('dv real',          dv_test_unproc[k],                                    dv_test_unproc[k])]
        fig, axes = plt.subplots(2, 2, figsize=(9, 8))
        for ax, (title, field, ref) in zip(axes.ravel(), panels):
            im = ax.imshow(field, vmin=ref.min(), vmax=ref.max())     # same color scale as the real field
            ax.set_title(title)
            ax.axis('off')
            fig.colorbar(im, ax=ax)
        fig.suptitle(f'Test pattern {k}')
        pdf.savefig(fig)
        plt.close(fig)
