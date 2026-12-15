import torch
import torchaudio
from torch.utils.data import Dataset
import os
import time

import augmentation
import main

class gtrDenoiseDataset(Dataset):
    def __init__(self, noisy: list[torch.Tensor], clean: list[torch.Tensor]):
        assert(len(noisy) == len(clean))
        self.noisy =  torch.stack(noisy)
        self.clean = torch.stack(clean)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (self.noisy[index], self.clean[index])

    def __len__(self) -> int: return self.noisy.shape[0]

def generateTensors():
    # get all clean audio files
    augmentation.traverseRaw()

    numFiles = len(augmentation.audioFiles)
    for i in range(numFiles):
        f = augmentation.audioFiles[i]
        clean = f
        noisy = f.replace(".wav", "_NOISY.wav")

        print(f"{i} of {numFiles} ({(i/numFiles):.4f}): {clean}")

        currentCleanWindows = main.windowAudioFile(clean)
        currentNoisyWindows = main.windowAudioFile(noisy)

        assert(len(currentCleanWindows) == len(currentNoisyWindows))

        print(f"saving...")
        for j in range(len(currentCleanWindows)):
            cleanTensor = currentCleanWindows[j]
            noisyTensor = currentNoisyWindows[j]

            cleanFilenameOnly = clean.split("audio/")[1]
            noisyFilenameOnly = noisy.split("audio/")[1]

            torch.save(cleanTensor, f"./tensors/{cleanFilenameOnly}.{j}.pt")
            torch.save(cleanTensor, f"./tensors/{noisyFilenameOnly}.{j}.pt")

        print()
        # print(len(currentCleanWindows))

def loadTensors():
    print("loadTensors()")

    startTime = time.perf_counter()

    cleanTensors: list[torch.Tensor] = []
    noisyTensors: list[torch.Tensor] = []

    tld = "./tensors/"
    for root,_,files in os.walk(tld):
        for i, file in enumerate(files):
            if file.endswith(".pt"):
                if "_NOISY" not in file: 
                    tensorPath = os.path.join(root, file)
                    cleanTensors.append(torch.load(tensorPath))

                    noisyTensorPath = tensorPath.replace(".wav", "_NOISY.wav")
                    noisyTensors.append(torch.load(noisyTensorPath))


                    print(f"{i=} {(i+1)/len(files):.8f}")

    endTime = time.perf_counter()
    print(f"{len(cleanTensors) + len(noisyTensors)} tensors loaded in {endTime - startTime:.2f} secs")

if __name__ == "__main__":
    loadTensors()
