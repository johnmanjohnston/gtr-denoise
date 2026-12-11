from pydub.audio_segment import AudioSegment, effects
import torch
import torchaudio
import torchcodec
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

def generateSTFT(path: str, frameOffset: int, numFrames: int) -> torch.Tensor:
    metadata = torchcodec.decoders.AudioDecoder(path).metadata
    assert(metadata.duration_seconds != None)
    assert(metadata.sample_rate != None)
    numSamples = metadata.duration_seconds*metadata.sample_rate
    print(f"{numSamples=}")

    waveform, _ = torchaudio.load(path, frame_offset=frameOffset, num_frames=numFrames)
    waveform = waveform.mean(dim=0)

    nfft = 256
    hopLength = nfft//2
    window = torch.hann_window(nfft).cpu()

    stft = torch.stft(
        waveform,
        nfft,
        hopLength,
        nfft,
        window,
        return_complex=True
    )

    return stft

def plotSTFT(stft: torch.Tensor, out: str) -> None:
    magnitude = torch.abs(stft)
    logd = 20*torch.log10(magnitude + 1e-8)

    plt.figure(figsize=(32, 4))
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

def windowAudioFile(path: str) -> None:
    WINDOW_LENGTH: int = 8192
    WINDOW_OVERLAP: int = WINDOW_LENGTH//4

    metadata = torchcodec.decoders.AudioDecoder(path).metadata
    assert(metadata.duration_seconds != None)
    assert(metadata.sample_rate != None)
    numSamples: int = int(metadata.duration_seconds*metadata.sample_rate)

    i: int = 0
    while i <= numSamples:
        frameOffset: int = i
        numFrames: int = min(WINDOW_LENGTH, numSamples - frameOffset)

        i += WINDOW_LENGTH-WINDOW_OVERLAP

        print(f"{frameOffset=}; {numFrames=}; numSamples-frameOffset={numSamples - frameOffset}")


# plotSTFT(
#     generateSTFT("./data/music/dataset4/Ibanez 2820/fast/pop/audio/pop_1_160BPM.wav", 992250-1000, 5000), 
#     "clean.png"
# )
# plotSTFT(
#     generateSTFT("./data/music/dataset4/Ibanez 2820/fast/pop/audio/pop_1_160BPM_NOISY.wav", 992250-1000, 5000), 
#     "noisy.png"
# )

windowAudioFile(f)
