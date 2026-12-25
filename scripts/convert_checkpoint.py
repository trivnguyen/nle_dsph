"""Write a 2.0 copy of an nle_dsph 1.x checkpoint, see `legacy.convert_checkpoint`.

The original file is not changed.

    python scripts/convert_checkpoint.py OLD.ckpt NEW.ckpt
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nle_dsph.legacy import convert_checkpoint  # noqa: E402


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
    converted = convert_checkpoint(checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(converted, args.output)

    position = converted['hyper_parameters'].get('position', 'target')
    print(f'{args.checkpoint} -> {args.output}, position {position!r}')


if __name__ == '__main__':
    main()
