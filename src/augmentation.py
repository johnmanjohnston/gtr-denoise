import os
from pydub import AudioSegment
from random import randint, random

audioFiles: list[str] = []
noiseSampleSources: list[str] = []

def traverseRaw():
    tld = "./data/music/"
    for root,_,files in os.walk(tld):
        for file in files:
            # this is for the for IDMT-SMT-GUITAR_V2 dataset
            # if "annotation" in root: 
            #     cmd = "rm -rf '" + os.path.join(root, file).split("annotation")[0] + "annotation'"
            #     print(cmd) 
            #     os.system(cmd)

            if file.lower().endswith(".wav") and file.lower().endswith("_noisy.wav") == False:
                audioFiles.append(os.path.join(root, file))

    print(f"clean: searched {tld} and found {len(audioFiles)} files")

    tld = "./data/noise/"
    for root,_,files in os.walk(tld):
        for file in files:
            if file.lower().endswith(".wav"):
                noiseSampleSources.append(os.path.join(root, file))

    print(f"noise: searched {tld} and found {len(noiseSampleSources)} files")

def synthesiseNoisyFiles():
    i=0
    for cleanAudioFile in audioFiles:
        print()
        # if i > 10: break 
        i+=1

        fn = cleanAudioFile.split(".wav")[0]
        noisyAudioFile = f"{fn}_NOISY.wav"

        noiseGain: float = -4 - (random()*8.0)

        print(f"{i}) {cleanAudioFile}")
        cleanAudio: AudioSegment = AudioSegment.from_file(cleanAudioFile)
        noiseSample: AudioSegment = AudioSegment.from_file(noiseSampleSources[randint(0, len(noiseSampleSources)-1)]) + noiseGain
        assert(len(noiseSample) > len(cleanAudio))

        offsetUpperBound = len(noiseSample) - len(cleanAudio)
        offset = randint(0, offsetUpperBound)
        noiseSample: AudioSegment = noiseSample[offset:offset + len(cleanAudio)]

        noisyAudio: AudioSegment = cleanAudio.overlay(noiseSample, 0, 
                                                      False, 1, 1)
        noisyAudio.export(noisyAudioFile, format="wav")

        print(f"\t{noisyAudioFile=}\n\t({noiseGain=}, {offset=})")
        # print(cleanAudioFile, noisyAudioFile, sep="\t")

def main():
    traverseRaw()
    synthesiseNoisyFiles()

if __name__ == "__main__":
    main()
