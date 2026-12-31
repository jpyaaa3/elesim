"""Compare one support strategy in eight measured brake snapshots.

All trials are developmental. A full single-environment replay is required
for acceptance, even if no measured hold fails in the diagnostic.
"""
import argparse
from pathlib import Path
import numpy as np

if __package__:
    from .go2_repair_home_parity import _read, replay
    from .go2_repair_home_support import LastContact, correction
    from .go2_compound_regression import _slip
else:
    from go2_repair_home_parity import _read, replay
    from go2_repair_home_support import LastContact, correction
    from go2_compound_regression import _slip


def run(root, assist=False):
    import elesim_sim.robot.go2 as go
    go.__path__.insert(0, str(Path(__file__).parent))
    import go2_flat_ab as ab
    from go2_compound_batch import Plant
    from elesim_sim.robot.go2.home_gait.diagonal import predict
    from elesim_sim.robot.go2.home_gait.straight_stand import StandTrajectory
    if assist:
        if __package__:
            from .go2_repair_home_receive import RearReceipt, receive
        else:
            from go2_repair_home_receive import RearReceipt, receive

    class Measured(StandTrajectory):
        def goals(self, *args):
            if self.direction < 0:
                return super().goals(*args)
            if assist:
                if not hasattr(self, 'receiver'):
                    self.receiver = RearReceipt(limit, len(args[0]))
                return receive(super().goals, self.receiver, args)
            # StandTrajectory.contact is its own boolean mask, replaced in
            # goals() on every solve. Store the policy separately.
            if not hasattr(self, 'last_contact_policy'):
                self.last_contact_policy = LastContact(limit, len(args[0]))
            goal, change, active, hold = correction(super().goals, self.last_contact_policy, args)
            return goal + change/self.ref["kp"], active, hold

    keys = ["W-000", "W-120", "W-140"] + [f"S-{i:03d}" for i in range(5)]
    trials = [_read(root, key) for key in keys]
    cfg = ab.load_app_config("/opt/elesim/config/config.yaml", mode="remote")
    plant = Plant(ab, cfg, predict)
    for limit in ((40., 80.) if assist else (0., 8., 16.)):
        snapshot, applied = replay(plant, trials, Measured)
        for trial, rows, target in zip(trials, snapshot, applied, strict=True):
            start, old = trial["begin"], trial["rows"]
            original = trial["targets"][0]
            delta = rows[start:]-old[start:]
            if abs(target[start]-original).max() > 1.e-5:
                raise RuntimeError("bad overlapping brake transfer")
            if not limit:
                print("PARITY", trial["name"], "xy_mm", 1000*np.linalg.norm(delta[:, 1:3], axis=1).max(),
                      "yaw_deg", abs(delta[:, 6]).max(), "entry_rad", abs(target[start]-original).max(),
                      "first_load_n", abs(delta[1, 10:14]).max(), flush=True)
            if trial["name"].startswith("W"):
                air = (rows[:, 10:14] < 1.).all(1)
                print("RECEIPT", limit, trial["name"], "air_ms", 10*int(air.sum()),
                      "yaw_deg", np.diff(rows[36::48, 6]).round(3),
                      "slip_mm", round(1000*_slip(rows), 3), flush=True)
        if plant.attempts:
            raise RuntimeError("unexpected solver access")
        family = "receive" if assist else "support"
        dest = root/f"home-{family}-{int(limit)}.npz"
        if dest.exists():
            raise FileExistsError(dest)
        np.savez_compressed(dest, cases=keys, snapshots=snapshot, targets=applied,
                            begins=[r["begin"] for r in trials])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receive", action="store_true",
                        help="test early rear-foot acceptance of the descending foreleg")
    args = parser.parse_args()
    run(args.out, args.receive)
