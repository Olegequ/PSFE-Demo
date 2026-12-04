"""Evaluate a LES prediction against the bundled reference frame."""

import argparse
import csv
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prediction', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=Path('example/frame_0002.npz'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.prediction, allow_pickle=False) as prediction, \
            np.load(args.reference, allow_pickle=False) as example:
        for key in ('frame_ids', 'times'):
            np.testing.assert_array_equal(prediction[key], example[key])
        for key in ('x', 'y'):
            np.testing.assert_allclose(prediction[key], example[key], rtol=0, atol=5e-7)
        x, y, frames, times = (example[key] for key in ('x', 'y', 'frame_ids', 'times'))
        values, reference = prediction['fields'], example['reference']
    if values.shape != reference.shape or values.shape[-1] != 3:
        raise ValueError('Expected matching LES arrays with the fields u, v, and p.')

    differences = values.astype(np.float64) - reference
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, x=x, y=y, frame_ids=frames, times=times, fields=values,
                        reference=reference, absolute_error=np.abs(differences))
    path = args.out.with_suffix('.csv')
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('field', 'mae', 'rmse', 'relative_l2'))
        for i, field in enumerate(('u', 'v', 'p')):
            error = differences[..., i]
            writer.writerow((field, np.mean(np.abs(error)), np.sqrt(np.mean(error**2)),
                             np.linalg.norm(error) / np.linalg.norm(reference[..., i].astype(np.float64))))
    print(path.read_text(encoding='utf-8'), end='')


if __name__ == '__main__':
    main()
