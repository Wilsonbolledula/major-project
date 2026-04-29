import pandas as pd
import numpy as np
import os

np.random.seed(42)

n = 200

data = {
    "StoryPoints": np.random.randint(1, 20, n),
    "Velocity": np.random.randint(10, 40, n),
    "SprintIndex": np.random.randint(1, 30, n),
    "Complexity": np.random.randint(1, 5, n),
}

df = pd.DataFrame(data)

df["Effort"] = (
    2 * df["StoryPoints"]
    + 0.5 * df["Velocity"]
    + 0.3 * df["SprintIndex"]
    + 4 * df["Complexity"]
    + np.random.normal(0, 5, n)
)

os.makedirs("data/raw", exist_ok=True)

df.to_csv("data/raw/sprint_data.csv", index=False)

print("Dataset generated successfully!")