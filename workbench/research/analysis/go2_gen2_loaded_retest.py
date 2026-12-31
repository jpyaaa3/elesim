"""Original exposure after subdivision. Never count this as fresh validation."""
from .go2_gen2_second_gate import COMMANDS, inspect
from .go2_gen2_screen import require


def original(groups):
    static, rail = {}, {}
    for family in ("tip", "matched", "rail65"):
        for direction in COMMANDS:
            name = ("rail65-cylinder-"+direction if family=="rail65"
                    else family+"-d2-"+direction+"-385")
            require(name in groups and groups[name][0]==direction, "missing original condition")
            pair = groups[name]
            dynamic = family=="rail65"
            for row in pair[1].values():
                load = row["transport"]
                require(load["mode"]==("G" if family=="tip" else "H")
                        and abs(load["load_kg"]-(.5 if dynamic else .25))<=1.e-7
                        and row["release"]==(420 if dynamic else 385)
                        and row["reached"]==bool(load["bounded"]), "wrong original plant")
                if row["reached"] and dynamic:
                    require(abs(load["span_mm"]-65)<=2 and 0<=load["rail_error_mm"]<=1
                            and load["arm"]["readback_confirmed"] and load["rates"]["complete"],
                            "missing actual rail motion")
            (rail if dynamic else static)[name] = pair
    require(len(groups)==24, "unexpected regression scene")
    a,b=inspect(static),inspect(rail)
    # Rail has one exposure per direction. Do not report a 16-scene screen.
    blocked = a["stop"] or b["stop"]
    return dict(original_static=a["seeds"], original_rail=b["seeds"],
                ready_for_screen=not blocked, stop=blocked, executed=24,
                eligible_for_A=False, promote=False)
