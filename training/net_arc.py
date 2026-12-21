"""Same six replicated comparisons as the raid task, with a new observer."""
import numpy as np

if __name__ != '__main__' or 'RAID_ROW' not in globals():
    from training.net_raid import RAID_ROW

ARC_SIZES = dict(train=2048, valid=512, test=640)


def arc_decode(raw, split):
    if split not in ARC_SIZES or len(raw) != ARC_SIZES[split]*RAID_ROW.size:
        raise ValueError('unexpected arc partition')
    records = np.array(list(RAID_ROW.iter_unpack(raw)), dtype=np.float64)
    x = records[:, :12].astype(np.int64)
    y = records[:, 12:].copy()
    if (not np.isin(x[:, :4], (0, 8)).all() or not np.isin(x[:, 4], range(1, 16)).all()
            or x[:, 5:7].max() > 8 or x[:, 6].min() == 0 or x[:, 8:].max() > 15
            or not np.where(x[:, 2] == 0, x[:, 7] == 6, np.isin(x[:, 7], (8, 9, 10))).all()
            or len(set(map(tuple, x))) != len(records)
            or not np.isfinite(y).all() or (np.abs(y[:, :3]) > 3000).any()
            or (y[:, 3:] < 0).any() or (y[:, 3:6] > x[:, 6:7]).any()
            or (y[:, 6:] > x[:, 4:5]).any()
            or np.max(abs(y[:, 3:]*6-np.rint(y[:, 3:]*6))) > 1e-9):
        raise ValueError('invalid arc inputs or outcomes')
    return dict(x=x, targets=y)
