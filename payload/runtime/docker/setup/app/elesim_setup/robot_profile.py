"""Explicit native installation choices. Reconfiguration reads installed YAML only."""
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class RobotProfile:
    name: str = ""
    device: str = ""
    baudrate: int | None = None
    claw: bool | None = None
    imu: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "RobotProfile":
        name = env.get("ELESIM_ROBOT_PROFILE", "").strip()
        if name not in ("", "arm-only", "arm-go2", "full"):
            raise ValueError("ELESIM_ROBOT_PROFILE must be arm-only, arm-go2 or full")
        device = env.get("ELESIM_ROBOT_DEVICE", "").strip()
        imu = env.get("ELESIM_ROBOT_IMU_DEVICE")
        for path in (device, imu):
            if path and (Path(path).parent == Path("/") or ".." in Path(path).parts
                         or not path.startswith("/dev/") or not path.isprintable()):
                raise ValueError("Robot serial paths must be under /dev/")
        baud = env.get("ELESIM_ROBOT_BAUDRATE")
        if baud is not None and (not baud.isdecimal() or not 0 < int(baud) < 2**31):
            raise ValueError("invalid ELESIM_ROBOT_BAUDRATE")
        claw = env.get("ELESIM_ROBOT_CLAW")
        if claw not in (None, "0", "1"):
            raise ValueError("ELESIM_ROBOT_CLAW must be 0 or 1")
        return cls(name, device, int(baud) if baud else None,
                   None if claw is None else claw == "1", imu)

    def apply(self, raw: dict) -> None:
        runtime, arm = raw["runtime"], raw["arm"]
        if self.name:
            runtime["use_go2"] = raw["go2"]["enabled"] = self.name != "arm-only"
            raw["camera"]["enabled"] = self.name == "full"
            if self.name != "full":
                runtime["imu_device"] = ""
        if self.device:
            runtime["device"] = self.device
        if self.imu is not None:
            runtime["imu_device"] = self.imu
        if self.baudrate is not None:
            arm["baudrate"] = self.baudrate
        if self.claw is not None:
            arm["claw_enabled"] = self.claw
        if runtime.get("imu_device") and runtime["imu_device"] == runtime.get("device"):
            raise ValueError("Robot motor and IMU devices must differ")
