"""M6.5：在新种子上连续干预 20 分钟，比较四个连续 5 分钟窗与滞后 1～5 段。"""

from .common import options
from .m6_4_closed_loop import compute


SEEDS = tuple(range(10101, 10113))
BLOCKS = 4


def main():
    from plotting.m6_continuous import redraw_persistence
    args = options("m6_5", parallel=True)
    compute(args.out, args.workers, SEEDS, BLOCKS)
    redraw_persistence(args.out/"data", args.out/"figures")


if __name__ == "__main__":
    main()
