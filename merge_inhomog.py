# Builds the 5000-simulation training set of inhomog: seeds 300 (inhomog_field_simulations_train) and 301-304 (inh_extra/b1-b4), same config otherwise
import numpy as np
files = ['inhomog_field_simulations_train.npz'] + [f'inh_extra/b{k}/inhomog_field_simulations_train_b{k}.npz' for k in (1, 2, 3, 4)]
parts = {}
for fn in files:
    with np.load(fn) as d:
        for key in d.files:
            parts.setdefault(key, []).append(d[key])
        print(fn, {key: d[key].shape for key in d.files}, flush=True)
merged = {key: np.concatenate(v, axis=0) for key, v in parts.items()}
np.savez('inhomog_field_simulations_train5000.npz', **merged)
print('Saved inhomog_field_simulations_train5000.npz', {key: v.shape for key, v in merged.items()}, flush=True)
