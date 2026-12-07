# How many MiniRocket features change when a constant is added to every value of a series?
import numpy as np, warnings
warnings.filterwarnings("ignore")
from aeon.transformations.collection.convolution_based import MiniRocket
rng = np.random.default_rng(0)
X = rng.normal(size=(20, 1, 60))                      # 20 random series, 1 channel, 60 time steps
t = MiniRocket(random_state=0).fit(X)
F1, F2 = t.transform(X), t.transform(X + 5.0)         # same series, shifted up by 5
changed = (np.abs(F1 - F2) > 1e-9).any(axis=0)
print(f"MiniRocket features: {F1.shape[1]}; share that change when +5 is added: {changed.mean():.3f}")
