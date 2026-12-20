# Happy, sad or angry?

A small 1D CNN got **12 of 24 recordings right** on four speakers it had never heard during training. It recognised seven angry clips but called half of the happy clips angry.

| Actual / predicted | Happy | Sad | Angry |
|---|---:|---:|---:|
| Happy | 2 | 2 | 4 |
| Sad | 4 | 3 | 1 |
| Angry | 0 | 1 | 7 |

The test set has eight clips per class, so always guessing one class would get 8 right. The model got four more. Macro F1 was 0.47. With only four test speakers, a different split could change the result substantially.

## Reproduce the 72-clip experiment

Download and extract `Audio_Speech_Actors_01-24.zip` from [RAVDESS](https://zenodo.org/records/1188976) into `data/`. The run above used the corresponding WAV files from [this mirror](https://github.com/emich20/ravdessdatasets).

```sh
python -m pip install -r requirements.txt
python speech.py data --subset
```

The subset uses the first statement and first repetition at both intensities. Actors 01–08 contribute 48 training clips. Actors 09–12 contribute the 24 test clips. Splitting by actor prevents the network from seeing a test speaker during training.

For a larger experiment, run `python speech.py data` with the full archive. This selects 576 clips across the same three emotions and reserves actors 21–24 for testing. The table above covers only the subset.

## From a WAV file to a prediction

The script resamples speech to 16 kHz and computes 20 mel-frequency cepstral coefficients every 10 ms. It samples 160 frames across the active speech region. Two convolution layers scan those frames for short patterns, then average pooling combines them into one prediction per clip. The weights and training normalization statistics are saved in `speech.pt`.

The labels describe acted expressions. They cannot establish what a speaker actually feels.

Data credit: S. R. Livingstone and F. A. Russo (2018), [RAVDESS](https://doi.org/10.1371/journal.pone.0196391), CC BY-NC-SA 4.0. Audio is excluded from this repository.
