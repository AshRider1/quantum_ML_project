import os
import glob
import pickle
import numpy as np
import matplotlib.pyplot as plt

BASE = "data/cartpole"
MAX_EPISODES = 5000

CONFIGS = [
    ("only_scaling", "w/o data re-uploading", "blue"),
    ("only_reuploading", "w/o trainable scaling", "red"),
    ("both", "data re-uploading and trainable scaling", "green"),
]


def load_runs(folder):
    runs = []

    for file in glob.glob(os.path.join(BASE, folder, "*_scores.pickle")):
        with open(file, "rb") as f:
            scores = np.array(pickle.load(f), dtype=float)

        if len(scores) < MAX_EPISODES:
            scores = np.pad(
                scores,
                (0, MAX_EPISODES - len(scores)),
                mode="edge"
            )

        runs.append(scores[:MAX_EPISODES])

    return np.array(runs)


fig, ax = plt.subplots(figsize=(9, 6))
inset = ax.inset_axes([0.48, 0.2, 0.48, 0.48])

for folder, label, color in CONFIGS:
    runs = load_runs(folder)

    mean = runs.mean(axis=0)
    std = runs.std(axis=0)
    episodes = np.arange(MAX_EPISODES)

    ax.plot(episodes, mean, label=label, color=color)
    ax.fill_between(
        episodes,
        mean - std,
        mean + std,
        color=color,
        alpha=0.2
    )

    inset.plot(episodes, mean, label=label, color=color)
    inset.fill_between(
        episodes,
        mean - std,
        mean + std,
        color=color,
        alpha=0.15
    )

ax.set_xlabel("Episode")
ax.set_ylabel("Score")
ax.set_xlim(0, 5000)
ax.set_ylim(0, 200)
ax.legend()

inset.set_xlim(0, 700)
inset.set_ylim(0, 200)
inset.legend(fontsize=7)

plt.tight_layout()
plt.savefig("figure4_reproduction.png", dpi=300)
plt.show()