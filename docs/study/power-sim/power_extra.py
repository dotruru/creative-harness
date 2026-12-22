import numpy as np
from scipy import stats
import power_sim as ps
rng = np.random.default_rng(7)
print("H1 recommended design (110 analysable, 80 videos, 50/person)")
for b in [0.2, 0.25, 0.3, 0.4]:
    print(b, ps.sim_h1(110, 80, 50, b, reps=600))
print("H1 sensitivity: video-by-group slope SD 0.6 (more idiosyncratic group taste)")
for b in [0.2, 0.3, 0.4]:
    print(b, ps.sim_h1(110, 80, 50, b, sd_vg=0.6, reps=600))
# H5: trial-level binary manipulation (previous video similar vs dissimilar), randomised order.
def sim_h5(n_part, trials, b, sd_p=1.0, sd_v=1.0, sd_slope=0.2, reps=1000):
    hits = 0
    for _ in range(reps):
        u = rng.normal(0, sd_p, n_part); s = rng.normal(0, sd_slope, n_part)
        w = rng.normal(0, sd_v, (n_part, trials))  # video draw per trial
        x = rng.random((n_part, trials)) < 0.5
        eta = 0.4 + u[:, None] + w + (b + s[:, None]) * (x - 0.5)
        y = rng.random((n_part, trials)) < 1 / (1 + np.exp(-eta))
        d = np.array([y[i, x[i]].mean() - y[i, ~x[i]].mean() for i in range(n_part)])
        t = stats.ttest_1samp(d, 0)
        hits += (t.statistic < 0) == (b < 0) and t.pvalue < 0.05
    return hits / reps
print("H5 (110 people, 50 trials): logit effect of 'previous video similar' on staying")
for b in [-0.1, -0.15, -0.2, -0.3]:
    print(b, sim_h5(110, 50, b))
