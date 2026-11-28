import torch
import torchaudio
import matplotlib.pyplot as plt
import numpy as np

import dataset

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{device=}")

dataset.traverseRaw()

