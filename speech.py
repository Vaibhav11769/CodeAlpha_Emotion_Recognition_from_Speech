import argparse
import wave
from pathlib import Path

import numpy as np
import torch
from scipy.fft import dct
from scipy.signal import resample_poly, stft
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn

EMOTIONS = ["happy", "sad", "angry"]


def mfcc(path):
    with wave.open(str(path)) as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (48000, 1, 2):
            raise ValueError(f"Expected 48 kHz mono PCM16: {path}")
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    signal = resample_poly(samples.astype(np.float32) / 32768, 1, 3)
    # 25 ms windows, 10 ms between frames at 16 kHz
    freq, _, spectrum = stft(signal, 16000, nperseg=400, noverlap=240, nfft=512)
    mel = 2595 * np.log10(1 + freq / 700)
    edges = np.linspace(0, mel[-1], 42)
    filters = np.maximum(0, 1 - abs(mel - edges[1:-1, None]) / edges[1])
    energy = filters @ (abs(spectrum) ** 2)
    coeff = dct(np.log(energy + 1e-10), axis=0, norm="ortho")[:20]
    # Keep frames near active speech, then sample an equal number per clip.
    power = energy.sum(axis=0)
    active = np.flatnonzero(power > power.max() * 0.001)
    if not active.size:
        raise ValueError(f"Silent recording: {path}")
    frames = np.linspace(active[0], active[-1], 160).round().astype(int)
    return coeff[:, frames].astype("float32")


def dataset(folder, subset):
    features, labels, actors = [], [], []
    for path in sorted(folder.rglob("03-01-*.wav"), key=lambda p: p.name):
        _, _, emotion, _, statement, repeat, actor = map(int, path.stem.split("-"))
        if emotion not in (3, 4, 5):
            continue
        if subset and (actor > 12 or statement != 1 or repeat != 1):
            continue
        features.append(mfcc(path))
        labels.append(emotion - 3)
        actors.append(actor)
    expected = 72 if subset else 576
    if len(features) != expected:
        raise ValueError(f"Expected {expected} clips, found {len(features)}. Check the dataset folder.")
    return torch.tensor(np.stack(features)), torch.tensor(labels), np.array(actors)


def train(folder, subset):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    x, y, actors = dataset(folder, subset)
    test = torch.tensor(actors > (8 if subset else 20))
    train_x, train_y = x[~test], y[~test]
    mean = train_x.mean((0, 2), keepdim=True)
    std = train_x.std((0, 2), keepdim=True).clamp_min(1e-6)
    train_x = (train_x - mean) / std

    model = nn.Sequential(
        nn.Conv1d(20, 32, 5), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(32, 64, 5), nn.BatchNorm1d(64), nn.ReLU(),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 3)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for epoch in range(35):
        for idx in torch.randperm(len(train_y)).split(16):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(train_x[idx]), train_y[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        pred = model((x[test] - mean) / std).argmax(1)
    print("Test actors", np.unique(actors[test]))
    print(confusion_matrix(y[test], pred))
    print(classification_report(y[test], pred, target_names=EMOTIONS, zero_division=0))
    torch.save(dict(weights=model.state_dict(), mean=mean, std=std), "speech.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--subset", action="store_true")
    args = parser.parse_args()
    train(args.folder, args.subset)
