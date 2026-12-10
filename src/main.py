from pydub.audio_segment import AudioSegment, effects
import torch
import torchaudio
import matplotlib.pyplot as plt
import numpy as np

import dataset

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_device(device)
torch.set_printoptions(profile="full")
print(f"{device=}")

# dataset.traverseRaw()

# # f = dataset.audioFiles[0]
f = "./data/music/dataset4/Ibanez 2820/fast/pop/audio/pop_1_160BPM.wav"
# print(f)
# t, sr = torchaudio.load(f)
# print(t.shape)
# plt.plot(t.mT.detach().cpu().numpy())
# plt.savefig("img.png")

def generateSTFT(path, out):
    # audio: AudioSegment = effects.normalize(AudioSegment.from_file(path), headroom=0.01)
    audio: AudioSegment = AudioSegment.from_file(path)
    samples: np.ndarray = np.array(audio.get_array_of_samples())

    print(samples)
    print(len(samples))

    sampleRate = 44100
    nfft = 256
    hopLength = nfft//2
    window = torch.hann_window(nfft)

    t: torch.Tensor = torch.from_numpy(samples).float()
    stft: torch.Tensor = torch.stft(t,
                                    nfft,
                                    hopLength,
                                    nfft,
                                    window,
                                    return_complex=True)

    # graphical
    magnitude = torch.abs(stft)
    logd = 20*torch.log10(magnitude + 1e-8)

    plt.figure(figsize=(24, 4))
    plt.imshow(
        logd.numpy(),
        aspect="auto",
        origin="lower",
        cmap="magma"
    )
    plt.colorbar(label="dB")
    plt.xlabel("time frames")
    plt.ylabel("freq bins")
    plt.tight_layout()
    plt.savefig(out)
    print(f"written to {out}")

generateSTFT("./data/music/dataset4/Ibanez 2820/fast/pop/audio/pop_1_160BPM.wav", "clean.png")
generateSTFT("./data/music/dataset4/Ibanez 2820/fast/pop/audio/pop_1_160BPM_NOISY.wav", "noisy.png")
