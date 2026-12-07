"""Run a structured coarse plan through the local frozen eight-member executor.

This command generates new motion; it does not replay an exported clip.
"""
import argparse
from pathlib import Path
from hvmf_engine import DEFAULT_ASSET_ROOT, generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True,
                        help='Fresh output directory; existing results are never overwritten')
    parser.add_argument('--asset-root', type=Path, default=DEFAULT_ASSET_ROOT)
    parser.add_argument('--model', choices=('MCL7', 'MCL8'), default='MCL8')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Output already exists; use a new run name.')
    generate(args.plan.resolve(), args.output.resolve(), args.asset_root.resolve(), args.model)


if __name__ == '__main__':
    main()
