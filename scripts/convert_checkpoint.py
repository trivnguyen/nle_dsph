"""Write a copy of an NLE checkpoint in the current format.

Renames old settings (position flags, num_transforms, num_bins,
act_name), moves the normalization buffers into `standardize`, and
gives old radius models the fixed pos stats of their radius
features. The original file is not changed.

    python scripts/convert_checkpoint.py OLD.ckpt NEW.ckpt
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nle_dsph.nle import NLE  # noqa: E402


def main() -> None:
    """Convert one checkpoint file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, help='Checkpoint to convert.')
    parser.add_argument('output', type=Path, help='Path of the converted copy.')
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f'{args.output} exists, not overwriting')
    if args.output.resolve() == args.checkpoint.resolve():
        raise SystemExit('output must differ from the input checkpoint')

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    converted = NLE._convert_old_checkpoint(checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)

    position = checkpoint['hyper_parameters']['position']
    print(f'{args.checkpoint} -> {args.output}')
    print(f'  position {position!r}, converted: {converted}')


if __name__ == '__main__':
    main()
