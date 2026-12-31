"""Inference-only yaw reversal on the sixteen frozen phase790 gripper paths.

The leg controller sees the switched case. The arm and payload validators
receive the exact original path only after both row identities have matched.
"""
from copy import deepcopy

if __package__:
    from . import go2_gen2_phase_roles as phase
    from .go2_gen2_surface_roles import V9, _checkpoint, _digest
else:
    import go2_gen2_phase_roles as phase
    from go2_gen2_surface_roles import V9, _checkpoint, _digest


# Ordered public turn panel. Each entry pins the complete switched input
# and the scene id to restore before checking the original phase790 digest.
_PINS = {
    (226101, "WQ"): ("9f1fac40c7c414f6bf5e55ebee9894cc752e38bca937e4aecebe0e42a9823aea",
                     "6b8ecc45f8b7eafd602c9d468d1463d956b9357add9de26b89119fc4ec0fb756"),
    (226102, "WE"): ("1d21efb760fa56e6281a4540f87001daf8ac68b63a906e16c00b4588be484d5a",
                     "6c841fef01ece7f85b6a33cafc2506790ca852eb13d1ca0d20ba69178c0eb23c"),
    (226102, "SQ"): ("7423187a7968e8a29e0faffececf9ed41280d80b6a66d587a14f9f42c2ca232e",
                     "106240ef8a7e61d612ae4b94e6af36db5aaa41557b8e15a3eaf36b7933cc0c69"),
    (226101, "SE"): ("584e845f1182124ba4cc2b7379064a276fadeeec60e0d758e1e3106da5978f71",
                     "ae41126c45764deefa926e573cde8ed45dfb40bcbacac6184578847bb651ae02"),
    (226101, "AQ"): ("04be809030256e1df9451f3138adfe3c6e122dd25c3fd099ceca557136439e0b",
                     "19d8194196827917df321509b5a31f32dc2c955286ac4b3f6b2fdce7bfcaccba"),
    (226102, "AE"): ("16b450ecc82ecede89341ad8fb4c3201198e8b590320fd66b67cb9e94913f8d4",
                     "d7e4b66309d68f703bf8ce9b93671a38c22d42754a297849a412db9b24446a85"),
    (226102, "DQ"): ("d316fa33f1f27f07dd19c6b5ac89ea839c7785e9ad504ba9595d9f2178b63ef3",
                     "20545500e484a5e6e704addaf87d1f761410926a2daa32fbb715fa1373c63236"),
    (226101, "DE"): ("0169b6047b20c6d5ccc12df7b1599ed828672e8608c83321789084a01b65ea6f",
                     "b923d686bdc7e1104476c9e5a1e0a98e98e2946c3eb4a8375faaff962fe19fd8"),
    (226102, "WQ"): ("798b220675696cace9fb444bbfbedc4dd032499365f86278c489bed3d02bd9e8",
                     "4e4d299c800e955921da758ae69b7eeaa12512595f71a6a26b1ee0cd820dfd3e"),
    (226101, "WE"): ("11aead87fd34e95c003b9a36ee96ab7b06a17c1939d66bfd42f57e4e413f420e",
                     "ac705db72a2564a29ca83cbb92816bc68be56656493982f891426581f056d4f0"),
    (226101, "SQ"): ("6f3b25ad10cb5c0833dd61b8ba5a74b6daa1522f69a4b3da12c9f4adb1c24636",
                     "f983207f6ddc7e1ef7afb8d974e1a0118f0534103743fb7ab3f8baec38a9d1dc"),
    (226102, "SE"): ("f2d610e4e7353604313922942a401336a98d19fea2fd5e7cf3fb6a75cdb111f5",
                     "a9cc82ce7d38f96b0e8bf4d7dab002607ea94e76ab2967e31da5d77553d4882e"),
    (226102, "AQ"): ("bf66fd6af654b18ff2fe37cc69ca3bd2f712afe03e446736faaab79101754c4e",
                     "9442b8242a8319f9154ed568888b194974c66b26ce0ba5aaa2a31ecdb2d6bc16"),
    (226101, "AE"): ("3f7faed82822074ab1faab442c7717303024e5a10bcb7d3576470630babff43b",
                     "39b8abafb7468127b15e83450dcede9b3294a7591c628f20326a78f4bd3ae8b9"),
    (226101, "DQ"): ("10f4a19379aa57ee521cf78ada21f9ba7904c48c3ceb52d9c5eb194d33718db1",
                     "cfb840b6587ee8d04cee86debbca74ee46aa10672570dc74baa5012d7c74a5ea"),
    (226102, "DE"): ("1f382cc763af87b5a015294c3a9b65c7b5da99e9a56a752e38b05fb689df8c7d",
                     "8c4f9cb5da7ee17f59cdb5970f496218ba8a82b8053e35cef5430b4f44b371de"),
}
BATCHES = dict(overlap=tuple(_PINS)[:8], control=tuple(_PINS)[8:])
ROWS = {key: value[0] for key, value in _PINS.items()}
ORIGINAL_SCENES = {key: value[1] for key, value in _PINS.items()}


def _source(row):
    if not isinstance(row, dict) or type(row.get("seed")) is not int or not isinstance(row.get("key"), str):
        raise ValueError("missing turn input")
    key = row["seed"], row["key"]
    if key not in ROWS or _digest(row) != ROWS[key]:
        raise ValueError("changed turn command, timing or physical input")
    return key


def _arm(row, key):
    original = dict(row, name=row["name"].removeprefix("turn-"), scene=ORIGINAL_SCENES[key])
    del original["switch"]
    phase._source(original)
    return original


def source(row):
    """Recover the unmodified arm registration from an unsigned turn input."""
    return deepcopy(_arm(row, _source(row)))


class _Registry:
    BATCHES = BATCHES
    ROWS = ROWS

    def __init__(self, weights, actors):
        self.WEIGHTS = weights
        self.ACTORS = actors

    def expand(self, public, weights, *, batch="overlap"):
        if (not isinstance(batch, str) or batch not in BATCHES
                or not isinstance(weights, dict) or weights.keys() != self.WEIGHTS.keys()
                or not isinstance(public, (list, tuple)) or tuple(map(_source, public)) != tuple(ROWS)):
            raise ValueError("wrong turn inputs, batch or actors")
        rows = dict(zip(ROWS, public, strict=True))
        for key, row in rows.items():
            _arm(row, key)
        specs = {tag: _checkpoint(tag, 10, str(weights[tag]), pin) for tag, pin in self.WEIGHTS.items()}
        trials = []
        for key in BATCHES[batch]:
            for label, tag in self.ACTORS.items():
                row = deepcopy(rows[key])
                row.update(name=label+"-"+row["name"], gen2_screen=label, robust=specs[tag].copy())
                if label.startswith("off"):
                    row["ablate"] = "off"
                trials.append(row)
        return trials

    def _check(self, case, label, actors):
        if (not isinstance(label, str) or label not in self.ACTORS or not isinstance(case, dict)
                or case.get("gen2_screen") != label or case.get("boot", True) is not True
                or not isinstance(case.get("name"), str) or not case["name"].startswith(label+"-")
                or not isinstance(case.get("robust"), dict)):
            raise ValueError("wrong turn actor or launch")
        row = case.copy()
        row.pop("boot", None)
        del row["gen2_screen"]
        actor = row.pop("robust")
        row["name"] = row["name"][len(label)+1:]
        if label.startswith("off") and row.pop("ablate", None) != "off":
            raise ValueError("missing turn intervention")
        key = _source(row)
        original = _arm(row, key)
        tag = self.ACTORS[label]
        if tag not in actors:
            actors[tag] = _checkpoint(tag, 10, actor.get("path"), self.WEIGHTS[tag])
        if actor != actors[tag]:
            raise ValueError("changed turn checkpoint or inference options")
        return key, row, original

    def check_role(self, case, label):
        """Arm worker only. The returned row does not carry the turn request."""
        return deepcopy(self._check(case, label, {})[2])

    def turn_row(self, case, label):
        """Return the complete physical schedule for independent scoring."""
        return deepcopy(self._check(case, label, {})[1])

    def check_panel(self, trials, *, batch=None):
        if (not isinstance(trials, (list, tuple)) or len(trials) != 8*len(self.ACTORS)
                or (batch is not None and (not isinstance(batch, str) or batch not in BATCHES))):
            raise ValueError("expected one complete turn panel")
        groups = BATCHES.values() if batch is None else [BATCHES[batch]]
        actors, order = {}, []
        for row in trials:
            label = row.get("gen2_screen") if isinstance(row, dict) else None
            key, _, _ = self._check(row, label, actors)
            order.append((key, label))
        if (len({"boot" in row for row in trials}) != 1
                or not any(order == [(k, label) for k in group for label in self.ACTORS] for group in groups)):
            raise ValueError("wrong turn order or mixed panels")


WEIGHTS = phase.WEIGHTS.copy()
ACTORS = {k: k for k in WEIGHTS}
_candidates = _Registry(WEIGHTS, ACTORS)
expand = _candidates.expand
check_panel = _candidates.check_panel
check_role = _candidates.check_role
turn_row = _candidates.turn_row
controls = _Registry(
    {**WEIGHTS, **{"prev"+k[2:]: V9[k] for k in WEIGHTS}},
    {"off226101": "dr226101", "off226102": "dr226102", "prev226101": "prev226101", "prev226102": "prev226102"},
)
