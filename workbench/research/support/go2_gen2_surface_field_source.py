"""Assemble both field trial sources from the authenticated free274 pair.

Only the registration imports change. The simulation worker already checks
the ordered plan before building Sim and each booted row before walking.
Source authentication and selection happen outside the Sim package.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


@dataclass(frozen=True)
class FieldSource:
    brake: str
    public: str
    free: str
    history: str
    certificate: str
    comparison: str
    retention: str
    gpu: int
    screen: str

    @property
    def lock(self):
        return f"go2-gen2-gpu{self.gpu}.lock"


STUDIES = {
    "toe259f": FieldSource("first248", "v9probe264toe259f0", "v2-free274", "v2-history286",
                           "v2-cert271", "v2-screen284", "v2-keep278", 2, "arc222tip"),
    "toe370": FieldSource("buffer370", "carry376a0", "v2-free387", "v2-history391",
                          "v2-cert385", "v2-screen389", "v2-keep390", 1, "bow223tip"),
    "toe413": FieldSource("joint413", "carry418a0", "v2-free428", "v2-history431",
                          "v2-cert426", "v2-screen429", "v2-keep430", 1, "bow223tip"),
}
BY_BRAKE = {s.brake: s for s in STUDIES.values()}
CONTROLLERS = {s+"259"+d for s in ("reach", "toe", "level") for d in "fs"} | STUDIES.keys()


_SOURCE = {
    "plain.py": "78e5a16cc5975dbb2fbc67ac1916ff03a2b46dafdc9a02533628839d40acd2ea",
    "trial.py": "74bae2f056ef5d1abe970f92addc89185aeff52239d304a2496553d40b0f405d",
}
FIELD = {
    "plain.py": "c1d12d47f22b691d501e6de9b207eb2863d4c356319f8a18f44463db67bcb0cb",
    "trial.py": "ac38051accf4f3ca0f7d6965391f07c4eba9acc24ca98f806fec71096844e031",
}
_FREE = b"    from go2_gen2_surface_free_roles import "
_FIELD = b"    from go2_gen2_surface_field_roles import "
_GUARDS = (b"check_panel\n    check_panel(plan)\n",
           b"check_role\n    check_role(case, case.get('gen2_screen'))\n")


def _script(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular free274 worker source")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != _SOURCE[path.name]:
        raise ValueError("changed free274 worker source")
    for guard in _GUARDS:
        if raw.count(_FREE + guard) != 1:
            raise ValueError("missing or duplicated free274 validation call")
        raw = raw.replace(_FREE + guard, _FIELD + guard, 1)
    if sha256(raw).hexdigest() != FIELD[path.name]:
        raise ValueError("changed field worker source")
    return raw


def scripts(folder):
    """Return verified plain.py and trial.py bytes without changing the kit."""
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("expected the free274 source directory")
    return {name: _script(folder/name) for name in _SOURCE}


def worker(folder, tag):
    """Select go2_compound_trial.py for the previously admitted controller."""
    if not isinstance(tag, str) or tag not in CONTROLLERS:
        raise ValueError("unknown surface support controller")
    if tag in ("toe370", "toe413"):
        return _script(Path(folder)/"plain.py")
    return scripts(folder)["trial.py" if tag.startswith("level") else "plain.py"]
