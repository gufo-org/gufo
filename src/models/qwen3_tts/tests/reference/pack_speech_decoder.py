#!/usr/bin/env python3
"""Pack the output of probe_speech_decoder.py into the committed fixture.

The full stages take 12 MB. A stage with more than SAMPLES values keeps SAMPLES
of them, spread over all channels and times: value i is element
i * STEP % size of the flat tensor. STEP is a prime that divides no stage size,
so no element repeats. speech_decoder_hip_test.cpp picks the same elements.
"""

import argparse
from pathlib import Path

import numpy as np

SAMPLES = 8192
STEP = 7919
STAGES = (
    ["quantizer", "pre_conv", "transformer"]
    + [f"upsample_{stage}_{block}" for stage in range(2) for block in range(2)]
    + [f"decoder_{index}" for index in range(6)]
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in STAGES:
        values = np.load(args.probe / f"{name}_output.npy").astype("<f4").reshape(-1)
        if values.size > SAMPLES:
            if values.size % STEP == 0:
                raise ValueError(f"{name}: {STEP} divides {values.size}")
            values = values[np.arange(SAMPLES) * STEP % values.size]
        np.save(args.out / f"{name}.npy", values)
    waveform = np.load(args.probe / "waveform.npy").astype("<f4").reshape(-1)
    # The last stage is the waveform itself, so it is stored once.
    if not np.array_equal(np.load(args.probe / "decoder_6_output.npy").reshape(-1), waveform):
        raise ValueError("the output convolution and the waveform differ")
    np.save(args.out / "waveform.npy", waveform)


if __name__ == "__main__":
    main()
