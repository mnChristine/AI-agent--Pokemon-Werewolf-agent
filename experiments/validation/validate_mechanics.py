"""Validate battle mechanics against REAL official-server battle logs (read-only).

For every damaging hit recorded in a seat's Showdown `protocol_log`, the exact
Gen 9 damage RANGE (rolls 85-100) is recomputed from:
  * the card the server dealt (species, item, ability, nature, EVs, level),
  * the Showdown data snapshot (base stats, types, move power / type / category),
  * the battle state reconstructed from the log (boosts, status, weather,
    terrain, screens, Helping Hand, crits, spread hits).
The real damage is checked against that range: our own side shows exact HP,
the opponent's side shows percentages, so those are checked more coarsely.

It also measures the AGENT's own estimate (engine.damage, the expected value
used in decisions) against reality, the calibration of its KO curve, the
turn-order consistency with priority / speed, and fixed-fraction residuals
(Leftovers, Life Orb, Sitrus Berry, burn, Rocky Helmet).

    python -m experiments.validation.validate_mechanics LOG.jsonl [LOG.jsonl ...] --out DIR
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from agent.pokemon import data
from agent.pokemon.data import norm
from agent.pokemon.engine import Field, damage as agent_damage, speed as agent_speed_fn, variable_power
from agent.pokemon.model import Move, build_mon, _stats_from_spread

LEVEL = 50
# Abilities whose damage effect this validator does NOT reproduce: hits involving them are excluded.
UNREPRODUCED_ABILITIES = {
    "technician", "sheerforce", "toughclaws", "ironfist", "strongjaw", "punkrock", "sharpness", "sniper",
    "analytic", "tintedlens", "transistor", "dragonsmaw", "steelworker", "rockypayload", "gorillatactics",
    "defeatist", "solarpower", "fluffy", "icescales",
    "heatproof", "waterbubble", "friendguard", "normalize",
    "sandforce", "reckless", "stakeout", "neuroforce", "megalauncher", "aurabreak", "fairyaura",
    "darkaura", "battery", "powerspot", "steelyspirit", "flowergift", "plus", "minus", "slowstart",
    "hustle", "torrent", "blaze", "overgrow", "swarm", "flashfire",
}
# Stamina (+1 Def when hit) needs no special case: its boosts appear as |-boost| lines and are tracked.
RUIN = {"tablets of ruin": "atk", "vessel of ruin": "spa", "sword of ruin": "def", "beads of ruin": "spd"}
TYPE_ITEMS = {"charcoal": "fire", "mysticwater": "water", "magnet": "electric", "miracleseed": "grass",
              "nevermeltice": "ice", "blackbelt": "fighting", "poisonbarb": "poison", "softsand": "ground",
              "sharpbeak": "flying", "twistedspoon": "psychic", "silverpowder": "bug", "hardstone": "rock",
              "spelltag": "ghost", "dragonfang": "dragon", "blackglasses": "dark", "metalcoat": "steel",
              "fairyfeather": "fairy", "silkscarf": "normal"}


def tr(x: float) -> int:
    return int(math.floor(x))


def modify(value: int, mod4096: int) -> int:
    """Showdown's modify(): apply a 4096-based modifier with round-half-down."""
    return tr((tr(value * mod4096) + 2048 - 1) / 4096)


def chain(mods: list[int]) -> int:
    m = 4096
    for x in mods:
        m = (m * x + 2048) >> 12
    return m


def boosted(stat: int, stage: int) -> int:
    stage = max(-6, min(6, stage))
    return tr(stat * (2 + stage) / 2) if stage >= 0 else tr(stat * 2 / (2 - stage))


class Poke:
    def __init__(self, player: str, species: str, card: dict | None):
        self.player, self.species, self.card = player, species, card
        entry = data.dex_lookup(species)
        self.types = list(entry["types"]) if entry else []
        self.stats = {k: int(v) for k, v in _stats_from_spread(entry["stats"], card).items()} if (entry and card) else {}
        self.item = norm((card or {}).get("item", ""))
        self.ability = norm((card or {}).get("ability", ""))
        self.boosts: Counter = Counter()
        self.status = ""
        self.hp: float | None = None
        self.maxhp: int | None = self.stats.get("hp")
        self.quark_stat = ""
        self.item_consumed = False

    def best_stat(self) -> str:
        return max(("atk", "def", "spa", "spd", "spe"), key=lambda k: self.stats.get(k, 0)) if self.stats else ""


def parse_hp(text: str):
    t = text.split()[0]
    if t == "0":
        return 0, None
    a, _, b = t.partition("/")
    return int(a), int(b) if b else None


def _ruin_active(ctx: dict, stat: str, who: "Poke") -> bool:
    return any(data.RUIN_ABILITIES.get(ab) == stat and key != (who.player, who.species)
               for key, ab in ctx["ruin_holders"].items())


def expected_range(att: Poke, defn: Poke, move: dict, ctx: dict, crit: bool, spread: bool) -> tuple[int, int] | None:
    raw = move["raw"]
    physical = move["category"] == "physical"
    bp = move["base_power"]
    ate = data.ATE_ABILITIES.get(att.ability)
    if ate and move["type"] == "normal":
        move = dict(move, type=ate)
    if move["id"] in data.VARIABLE_POWER:
        a_mon = build_mon({"species": att.species}, att.card)
        d_mon = build_mon({"species": defn.species}, defn.card)
        vp = variable_power(a_mon, Move(move["id"], move["type"], move["category"], bp, move["accuracy"]), d_mon)
        if vp is None:
            return None
        bp = int(vp)
    if not bp or move["id"] in data.FIXED_DAMAGE or move["id"] in data.HALF_HP:
        return None
    bp_mods = []
    if ctx.get("helped"):
        bp_mods.append(6144)
    terrain = ctx.get("terrain", "")
    grounded = "flying" not in att.types and att.ability != "levitate"
    if grounded and ((terrain == "electricterrain" and move["type"] == "electric") or
                     (terrain == "grassyterrain" and move["type"] == "grass") or
                     (terrain == "psychicterrain" and move["type"] == "psychic")):
        bp_mods.append(5325)
    if TYPE_ITEMS.get(att.item) == move["type"]:
        bp_mods.append(4915)
    d_grounded = "flying" not in defn.types and defn.ability != "levitate" and defn.item != "airballoon"
    if terrain == "grassyterrain" and move["id"] in ("earthquake", "bulldoze", "magnitude") and d_grounded:
        bp_mods.append(2048)
    if ate and move["type"] == ate:
        bp_mods.append(4915)
    bp = max(1, modify(bp, chain(bp_mods))) if bp_mods else bp
    # Attack
    off_stat = "atk" if physical else "spa"
    if raw.get("overrideOffensiveStat") == "def":
        off_stat = "def"
    def_stat = "def" if (physical or raw.get("overrideDefensiveStat") == "def") else "spd"
    a_stage = att.boosts[off_stat]
    d_stage = defn.boosts[def_stat]
    if defn.ability == "unaware":
        a_stage = 0  # Unaware ignores the attacker's offensive stages
    if att.ability == "unaware":
        d_stage = 0  # ... and the defender's defensive stages
    if crit:
        a_stage, d_stage = max(0, a_stage), min(0, d_stage)
    atk = boosted(att.stats[off_stat], a_stage)
    a_mods = []
    if att.item == "choiceband" and physical or att.item == "choicespecs" and not physical:
        a_mods.append(6144)
    if att.ability in ("hugepower", "purepower") and physical:
        a_mods.append(8192)
    if att.quark_stat == off_stat:
        a_mods.append(5325)
    if att.ability == "guts" and att.status and physical:
        a_mods.append(6144)
    if att.ability == "supremeoverlord" and ctx["fainted"].get(att.player):
        a_mods.append(4096 + 410 * min(5, ctx["fainted"][att.player]))
    if _ruin_active(ctx, off_stat, att):
        a_mods.append(3072)
    atk = max(1, modify(atk, chain(a_mods))) if a_mods else atk
    dfn = boosted(defn.stats[def_stat], d_stage)
    d_mods = []
    if defn.item == "assaultvest" and def_stat == "spd":
        d_mods.append(6144)
    if defn.quark_stat == def_stat:
        d_mods.append(5325)
    if defn.item == "eviolite" and data.is_nfe(defn.species):
        d_mods.append(6144)
    if _ruin_active(ctx, def_stat, defn):
        d_mods.append(3072)
    w0 = ctx.get("weather", "")
    if (w0 == "sandstorm" and def_stat == "spd" and "rock" in defn.types) or (
            w0 in ("snow", "snowscape") and def_stat == "def" and "ice" in defn.types):
        d_mods.append(6144)
    dfn = max(1, modify(dfn, chain(d_mods))) if d_mods else dfn
    base = tr(tr(tr(2 * LEVEL / 5 + 2) * bp * atk / dfn) / 50) + 2
    eff = data.effectiveness(move["type"], defn.types, defn.ability)
    if move["type"] == "ground" and ("flying" in defn.types or defn.ability == "levitate" or defn.item == "airballoon"):
        eff = 0.0
    if eff == 0:
        return (0, 0)
    out = []
    for roll in (85, 100):
        d = base
        if spread:
            d = modify(d, 3072)
        w = ctx.get("weather", "")
        if w in ("sunnyday", "desolateland") and move["type"] in ("fire", "water"):
            d = modify(d, 6144 if move["type"] == "fire" else 2048)
        if w in ("raindance", "primordialsea") and move["type"] in ("fire", "water"):
            d = modify(d, 6144 if move["type"] == "water" else 2048)
        if crit:
            d = tr(d * 1.5)
        d = tr(d * roll / 100)
        if move["type"] in att.types:
            d = modify(d, 8192 if att.ability == "adaptability" else 6144)
        d = tr(d * eff)
        if physical and att.status == "brn" and att.ability != "guts" and move["id"] != "facade":
            d = modify(d, 2048)
        f_mods = []
        side_screens = ctx["screens"].get(defn.player, set())
        if not crit and ((physical and ({"reflect", "auroraveil"} & side_screens)) or
                         (not physical and ({"lightscreen", "auroraveil"} & side_screens))):
            f_mods.append(2732)
        if defn.ability in ("multiscale", "shadowshield") and ctx.get("def_full"):
            f_mods.append(2048)
        if defn.ability in ("filter", "solidrock", "prismarmor") and eff > 1:
            f_mods.append(3072)
        if att.item == "expertbelt" and eff > 1:
            f_mods.append(4915)
        if att.item == "lifeorb":
            f_mods.append(5324)
        if data.RESIST_BERRY.get(defn.item) == move["type"] and (eff > 1 or move["type"] == "normal"):
            f_mods.append(2048)
        if f_mods:
            d = modify(d, chain(f_mods))
        out.append(max(1, d))
    return out[0], out[1]


def exclusion_reason(att: Poke, defn: Poke, move: dict) -> str:
    if not att.stats or not defn.stats:
        return f"card or species unknown ({att.species if not att.stats else defn.species})"
    for who in (att, defn):
        if who.ability in UNREPRODUCED_ABILITIES:
            return f"ability {who.ability}"
    if move["id"] in data.FIXED_DAMAGE or move["id"] in data.HALF_HP:
        return "fixed-damage move"
    if move["id"] in data.MULTI_HIT or move["id"] in data.TRIPLE_POWER:
        return "multi-hit move (checked per hit below)"
    if move["raw"].get("callbacks") and "onBasePower" in move["raw"]["callbacks"] \
            and move["id"] not in data.VARIABLE_POWER:
        return "move with power-changing handler"
    return ""


def priority_of(p: Poke, move: dict, ctx: dict) -> int:
    pr = move["priority"]
    if p.ability == "prankster" and move["category"] == "status":
        pr += 1
    if move["id"] == "grassyglide" and ctx.get("terrain") == "grassyterrain":
        pr += 1
    if p.ability == "galewings" and move["type"] == "flying" and p.hp == p.maxhp:
        pr += 1
    return pr


def speed_of(p: Poke, ctx: dict) -> float | None:
    if not p.stats:
        return None
    s = boosted(p.stats["spe"], p.boosts["spe"])
    if p.item == "choicescarf":
        s = tr(s * 1.5)
    if p.quark_stat == "spe":
        s = tr(s * 1.5)
    if p.player in ctx["tailwind"]:
        s *= 2
    if p.status == "par":
        s = tr(s * 0.5)
    return s


def analyse_stream(lines: list[str], me: str, cards: dict, res: dict) -> None:
    pokes: dict[tuple[str, str], Poke] = {}
    slot: dict[str, tuple[str, str]] = {}  # "p1a" -> (player, species id)
    name_to_species: dict[tuple[str, str], str] = {}
    ctx = {"weather": "", "terrain": "", "trickroom": False, "tailwind": set(), "screens": defaultdict(set),
           "ruin_holders": {}, "fainted": Counter(), "helped": False}
    helped: set = set()
    turn_moves: list = []
    turn_speed_events = False
    cur = None  # (attacker poke, move entry, spread flag, targets hit)
    crits: set = set()
    hits_per_target: Counter = Counter()
    multi: dict = {}  # id(target) -> running total of one multi-hit move use
    turn_start_tr = False

    def flush_multi():
        for (att, p, mv, prev0, total, spread, crit) in multi.values():
            if crit or not (att.card and p.card) or prev0 is None:
                continue
            a_mon, d_mon, fld = agent_view(att, p, ctx, me)
            d_mon.hp = (prev0 / p.maxhp) if p.maxhp else 1.0
            pred = agent_damage(a_mon, Move(mv["id"], mv["type"], mv["category"], mv["base_power"], 100),
                                d_mon, fld, spread=spread) * (p.maxhp or 100)
            res["multihit_error"].append({"move": mv["id"], "item": att.item, "pred": min(pred, prev0),
                                          "real": total, "maxhp": p.maxhp or 100, "ko": p.hp == 0})
        multi.clear()

    def who(ident: str) -> Poke | None:
        m = re.match(r"^(p\d)([ab]?):\s*(.+)$", ident.strip())
        if not m:
            return None
        player, pos, name = m.group(1), m.group(2), m.group(3)
        key = slot.get(player + pos) if pos else None
        if key is None:
            sp = name_to_species.get((player, norm(name)), norm(name))
            key = (player, sp)
        return pokes.get(key)

    def flush_turn():
        nonlocal turn_moves, turn_speed_events
        for (p1, m1, pr1, sp1, tr1, as1), (p2, m2, pr2, sp2, tr2, as2) in zip(turn_moves, turn_moves[1:]):
            if p1.player == p2.player and p1 is p2:
                continue
            # The AGENT's own speed estimate (engine.speed) vs the order that really happened.
            if pr1 == pr2 and tr1 == tr2 and not turn_speed_events and as1 is not None and as2 is not None \
                    and sp1 is not None and sp2 is not None and sp1 != sp2:
                agent_first = as1 > as2 if not tr1 else as1 < as2
                res["agent_order"]["consistent" if agent_first else "violation"] += 1
            if pr1 != pr2:
                res["order"]["consistent" if pr1 > pr2 else "violation_priority"] += 1
                continue
            if sp1 is None or sp2 is None or sp1 == sp2 or turn_speed_events or tr1 != tr2:
                res["order"]["indeterminate"] += 1
                continue
            faster_first = sp1 > sp2
            # Turn order is fixed when the turn starts: use Trick Room as it was then (tr1), not at turn end.
            ok = (not faster_first) if tr1 else faster_first
            res["order"]["consistent" if ok else "violation_speed"] += 1
            if not ok:
                res["order_violations"].append({"turn_moves": f"{p1.species}({sp1}) {m1} -> {p2.species}({sp2}) {m2}",
                                                "trickroom": tr1, "tailwind": sorted(ctx["tailwind"])})
        turn_moves, turn_speed_events = [], False

    for line in lines:
        if not line.startswith("|"):
            continue
        parts = line.split("|")
        tag = parts[1] if len(parts) > 1 else ""
        if tag in ("switch", "drag", "replace"):
            m = re.match(r"^(p\d)([ab]):\s*(.+)$", parts[2].strip())
            sp = norm(parts[3].split(",")[0])
            player = m.group(1)
            name_to_species[(player, norm(m.group(3)))] = sp
            key = (player, sp)
            if key not in pokes:
                pokes[key] = Poke(player, sp, cards.get(sp))
            p = pokes[key]
            p.boosts, p.quark_stat = Counter(), ""
            old = slot.get(player + m.group(2))
            if old is not None:
                ctx["ruin_holders"].pop(old, None)
            slot[player + m.group(2)] = key
            hp, mx = parse_hp(parts[4]) if len(parts) > 4 else (None, None)
            if player == me and mx:
                p.hp, p.maxhp = hp, mx
                res["hp_check"]["match" if p.stats.get("hp") == mx else "mismatch"] += 1
            elif hp is not None:
                p.hp = hp * (p.maxhp or 100) / 100 if mx == 100 or mx is None else hp
            continue
        if tag == "turn":
            flush_multi()
            flush_turn()
            turn_start_tr = ctx["trickroom"]
            helped = set()
            continue
        if tag in ("-boost", "-unboost") and len(parts) > 4:
            p = who(parts[2])
            if p:
                p.boosts[norm(parts[3])] += int(parts[4]) * (1 if tag == "-boost" else -1)
                if norm(parts[3]) == "spe":
                    turn_speed_events = True
            continue
        if tag in ("-clearboost", "-clearallboost"):
            for p in pokes.values():
                if tag == "-clearallboost" or (who(parts[2]) is p):
                    p.boosts = Counter()
            continue
        if tag == "-status":
            p = who(parts[2])
            if p:
                p.status = norm(parts[3])[:3]
            continue
        if tag == "-curestatus":
            p = who(parts[2])
            if p:
                p.status = ""
            continue
        if tag == "-weather":
            ctx["weather"] = "" if norm(parts[2]) == "none" else norm(parts[2])
            continue
        if tag in ("-fieldstart", "-fieldend"):
            what = norm(parts[2].replace("move:", ""))
            if what == "trickroom":
                ctx["trickroom"] = tag == "-fieldstart"
            elif "terrain" in what:
                ctx["terrain"] = what if tag == "-fieldstart" else ""
            continue
        if tag in ("-sidestart", "-sideend"):
            player = parts[2].split(":")[0].strip()
            what = norm(parts[3].replace("move:", ""))
            if what == "tailwind":
                (ctx["tailwind"].add if tag == "-sidestart" else ctx["tailwind"].discard)(player)
                turn_speed_events = True
            elif what in ("reflect", "lightscreen", "auroraveil"):
                (ctx["screens"][player].add if tag == "-sidestart" else ctx["screens"][player].discard)(what)
            continue
        if tag == "-ability" and len(parts) > 3:
            ab = parts[3].strip().lower()
            if norm(ab) in data.RUIN_ABILITIES:
                p = who(parts[2])
                if p:
                    ctx["ruin_holders"][(p.player, p.species)] = norm(ab)
            continue
        if tag == "-enditem" and len(parts) > 3:
            p = who(parts[2])
            if p:
                p.item, p.item_consumed = "", True
            continue
        if tag == "cant" and len(parts) > 3:
            res["checks"]["cant_" + norm(parts[3])] += 1
        if tag in ("switch",) and cur is not None:
            pass
        if tag in ("-activate", "-start") and len(parts) > 3:
            p = who(parts[2])
            txt = norm(parts[3])
            if p and ("quarkdrive" in txt or "protosynthesis" in txt):
                stat = txt.replace("quarkdrive", "").replace("protosynthesis", "").replace("ability", "")
                p.quark_stat = stat if stat in ("atk", "def", "spa", "spd", "spe") else p.best_stat()
            continue
        if tag == "-end" and len(parts) > 3 and ("Quark Drive" in parts[3] or "Protosynthesis" in parts[3]):
            p = who(parts[2])
            if p:
                p.quark_stat = ""
            continue
        if tag == "-activate" and len(parts) > 3 and norm(parts[3]) in ("moveprotect", "protect"):
            res["checks"]["protect_blocked_a_move"] += 1
        if tag == "-singleturn" and len(parts) > 3 and "Helping Hand" in parts[3]:
            p = who(parts[2])
            if p:
                helped.add(id(p))
            continue
        if tag == "move" and len(parts) > 3:
            flush_multi()
            att = who(parts[2])
            mv = data.move_info(parts[3])
            spread = any(x.startswith("[spread]") for x in parts[4:])
            cur = (att, mv, spread) if (att and mv) else None
            crits = set()
            hits_per_target = Counter()
            if att and mv:
                turn_moves.append((att, mv["id"], priority_of(att, mv, ctx), speed_of(att, ctx), turn_start_tr,
                                   agent_speed(att, ctx, me)))
            continue
        if tag == "-crit":
            p = who(parts[2])
            if p:
                crits.add(id(p))
            continue
        if tag == "-damage" and len(parts) > 3:
            p = who(parts[2])
            if not p:
                continue
            new_hp, mx = parse_hp(parts[3])
            exact = p.player == me
            from_tag = next((x for x in parts[4:] if x.startswith("[from]")), "")
            prev = p.hp
            if exact:
                p.hp = new_hp
            else:
                p.hp = new_hp * (p.maxhp or 100) / 100 if new_hp is not None else 0
            if from_tag:
                check_residual(p, prev, from_tag, exact, res)
                continue
            if cur is None or prev is None:
                continue
            att, mv, spread = cur
            hits_per_target[id(p)] += 1
            if mv["category"] == "status":
                continue
            reason = exclusion_reason(att, p, mv)
            if reason.startswith("multi-hit") and (mv["id"] in data.MULTI_HIT or mv["id"] in data.TRIPLE_POWER) \
                    and not any(w.ability in UNREPRODUCED_ABILITIES for w in (att, p)):
                k = id(p)
                if k not in multi:
                    multi[k] = [att, p, mv, prev, 0.0, spread, False]
                multi[k][4] += prev - p.hp
                multi[k][6] = multi[k][6] or id(p) in crits
                res["damage"]["excluded"]["multi-hit move (checked as a total)"] += 1
                continue
            if reason and not reason.startswith("multi-hit"):
                res["damage"]["excluded"][reason] += 1
                continue
            single_hit = not reason
            real = (prev - p.hp) if exact else (prev - p.hp)
            ctxx = dict(ctx, helped=id(att) in helped, def_full=bool(p.maxhp and prev is not None and prev >= p.maxhp - 0.5))
            rng = expected_range(att, p, mv, ctxx, id(p) in crits, spread) if single_hit or mv["id"] in data.MULTI_HIT else None
            if mv["id"] in data.MULTI_HIT or mv["id"] in data.TRIPLE_POWER:
                res["damage"]["excluded"]["multi-hit move (checked as a total)"] += 1
                k = id(p)
                if k not in multi:
                    multi[k] = [att, p, mv, prev, 0.0, spread, False]
                multi[k][4] += real
                multi[k][6] = multi[k][6] or id(p) in crits
                continue
            if rng is None:
                res["damage"]["excluded"]["power not computable"] += 1
                continue
            lo, hi = rng
            killed = p.hp == 0
            if exact:
                ok = lo - 1 <= real <= hi + 1 or (killed and real <= hi + 1)
                bucket = "own_exact"
            else:
                mxhp = p.maxhp or 100
                lo_p, hi_p = 100 * lo / mxhp, 100 * hi / mxhp
                real_p = 100 * real / mxhp
                ok = lo_p - 1.5 <= real_p <= hi_p + 1.5 or (killed and real_p <= hi_p + 1.5)
                bucket = "foe_percent"
            res["damage"][bucket]["in_range" if ok else "out_of_range"] += 1
            if spread:
                res["checks"]["spread_hit_" + ("in_range" if ok else "out_of_range")] += 1
            if att.player == p.player:
                res["checks"]["friendly_fire_hit_" + ("in_range" if ok else "out_of_range")] += 1
            if not ok:
                res["damage_outliers"].append({"attacker": att.species, "move": mv["id"], "defender": p.species,
                                               "real": round(real, 1), "range": [lo, hi], "crit": id(p) in crits,
                                               "spread": spread, "side": bucket})
            # The agent's own estimate (expected damage, no crit) vs reality.
            if id(p) not in crits and att.card and p.card:
                a_mon, d_mon, fld = agent_view(att, p, ctx, me)
                d_mon.hp = (prev / p.maxhp) if p.maxhp else 1.0
                pred = agent_damage(a_mon, Move(mv["id"], mv["type"], mv["category"], mv["base_power"], 100),
                                    d_mon, fld, spread=spread) * (p.maxhp or 100)
                # Damage can't exceed the HP the target had: compare on that capped scale.
                res["agent_error"].append({"pred": min(pred, prev), "real": real, "mid": min((lo + hi) / 2, prev),
                                           "maxhp": p.maxhp or 100, "ko": killed, "side": bucket,
                                           "mechanics": mechanics_involved(att, p, mv, ctx)})
                hp_before = prev
                x = pred / max(hp_before, 1e-9)
                p_ko = max(0.0, min(1.0, (x - 0.85) / 0.3))
                res["ko_calibration"].append({"p_ko": p_ko, "ko": killed})
            continue
        if tag == "-heal" and len(parts) > 3:
            p = who(parts[2])
            if p:
                new_hp, _ = parse_hp(parts[3])
                prev = p.hp
                p.hp = new_hp if p.player == me else new_hp * (p.maxhp or 100) / 100
                from_tag = next((x for x in parts[4:] if x.startswith("[from]")), "")
                if from_tag:
                    check_residual(p, prev, from_tag, p.player == me, res, heal=True)
            continue
        if tag == "faint":
            p = who(parts[2])
            if p:
                p.hp = 0
                ctx["ruin_holders"].pop((p.player, p.species), None)
                ctx["fainted"][p.player] += 1
            continue
    flush_multi()
    flush_turn()


def agent_speed(x: Poke, ctx: dict, me: str):
    if not x.card:
        return None
    m, _, fld = agent_view(x, x, ctx, me)
    return agent_speed_fn(m, tailwind=x.player in ctx["tailwind"], field=fld)


def agent_view(att: Poke, defn: Poke, ctx: dict, me: str):
    """The agent's own Mon / Field view of this hit (what engine.damage sees in a real decision)."""
    mons = []
    for x in (att, defn):
        m = build_mon({"species": x.species}, x.card)
        m.boosts = {k: v for k, v in x.boosts.items() if v}
        m.status = x.status
        m.side = "me" if x.player == me else "foe"
        m.boost_stat = x.quark_stat
        m.item_consumed = x.item_consumed
        m.allies_fainted = ctx["fainted"].get(x.player, 0)
        mons.append(m)
    ruin = tuple(sorted({(ab, key[1]) for key, ab in ctx["ruin_holders"].items()}))
    other = next((pl for pl in ("p1", "p2") if pl != me), "")
    fld = Field(weather=ctx["weather"], terrain=ctx["terrain"], ruin=ruin,
                my_screens=frozenset(ctx["screens"].get(me, set())), opp_screens=frozenset(ctx["screens"].get(other, set())))
    return mons[0], mons[1], fld


def mechanics_involved(att: Poke, defn: Poke, mv: dict, ctx: dict) -> list[str]:
    """Which of the newly modelled mechanics bear on this hit (for per-mechanic error reports)."""
    out = []
    for x, role in ((att, "att"), (defn, "def")):
        if x.quark_stat:
            out.append(f"{x.ability}")
        if x.item == "eviolite" and role == "def":
            out.append("eviolite")
        if x.ability == "guts" and x.status and role == "att":
            out.append("guts")
        if x.ability in data.ATE_ABILITIES and role == "att" and mv["type"] == "normal":
            out.append(x.ability)
        if role == "def" and data.RESIST_BERRY.get(x.item) == mv["type"]:
            out.append("resistberry")
    if ctx["ruin_holders"]:
        out.append("ruin")
    if ctx.get("weather") == "sandstorm" and "rock" in defn.types and mv["category"] == "special":
        out.append("sand_spd")
    if any(ctx["screens"].values()):
        out.append("screens")
    if att.ability == "supremeoverlord" and ctx["fainted"].get(att.player):
        out.append("supremeoverlord")
    return sorted(set(out))


def check_residual(p: Poke, prev, from_tag: str, exact: bool, res: dict, heal: bool = False) -> None:
    if not exact or prev is None or not p.maxhp or p.hp is None:
        return
    tag = norm(from_tag.replace("[from]", ""))
    delta = abs(p.hp - prev)
    expect = {"itemleftovers": p.maxhp // 16, "itemlifeorb": p.maxhp // 10, "itemsitrusberry": p.maxhp // 4,
              "brn": p.maxhp // 16, "grassyterrain": p.maxhp // 16}.get(tag)
    if expect is None:
        res["residual"]["not_checked:" + tag] += 1
        return
    capped = p.hp == 0 or (heal and p.hp == p.maxhp)
    ok = delta == max(1, expect) or (capped and delta <= max(1, expect))
    res["residual"][("ok:" if ok else "MISMATCH:") + tag] += 1


def by_mechanic(errs: list, mae) -> dict:
    tags = sorted({t for e in errs for t in e.get("mechanics", [])})
    out = {t: {"hits": len(sub), "mae_pct": mae(sub, "pred"),
               "bias_pct": round(sum((i["pred"] - i["real"]) / i["maxhp"] * 100 for i in sub) / len(sub), 2)}
           for t in tags for sub in [[e for e in errs if t in e.get("mechanics", [])]]}
    plain = [e for e in errs if not e.get("mechanics")]
    out["(none of these)"] = {"hits": len(plain), "mae_pct": mae(plain, "pred")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", default="experiments/validation/out")
    ap.add_argument("--agent-engine", default="current", choices=["current", "v3_0_0"],
                    help="whose damage / speed estimate to score (v3_0_0 = the frozen 3.0.0 engine)")
    args = ap.parse_args()
    if args.agent_engine == "v3_0_0":
        global agent_damage, agent_speed_fn
        from experiments.baselines.pokemon_v3_0_0 import engine as old

        agent_damage = lambda a, m, d, f, spread=False: old.damage(  # noqa: E731
            a, m, d, old.Field(weather=f.weather, terrain=f.terrain), spread=spread)
        agent_speed_fn = lambda m, tailwind=False, field=None: old.speed(m, tailwind=tailwind)  # noqa: E731
    res = {"damage": {"own_exact": Counter(), "foe_percent": Counter(), "excluded": Counter()},
           "damage_outliers": [], "agent_error": [], "ko_calibration": [], "order": Counter(),
           "order_violations": [], "residual": Counter(), "hp_check": Counter(), "streams": [], "checks": Counter(),
           "multihit_error": [], "agent_order": Counter()}
    # Card sets are fixed per card id across matches (verified: identical in every log), so one
    # pool from all logs also covers cards drafted before a seat's first draft observation.
    cards: dict[str, dict] = {}
    for path in args.logs:
        for x in open(path, encoding="utf-8"):
            o = json.loads(x).get("observation") or {}
            if isinstance(o, dict):
                for c in o.get("available_cards") or []:
                    cards[norm(c["species"])] = c
    for path in args.logs:
        entries = [json.loads(x) for x in open(path, encoding="utf-8")]
        by_player: dict[str, list[str]] = {}
        for e in entries:
            o = e.get("observation") or {}
            team = o.get("team") if isinstance(o, dict) else None
            log = o.get("protocol_log") if isinstance(o, dict) else None
            if isinstance(team, dict) and team and isinstance(log, list):
                player = next(iter(team)).split(":")[0].strip()
                if len(log) > len(by_player.get(player, [])):
                    by_player[player] = log
        for player, lines in sorted(by_player.items()):
            res["streams"].append(f"{Path(path).name}:{player} ({len(lines)} lines)")
            analyse_stream(lines, player, cards, res)

    def mae(items, key):
        return round(sum(abs(i[key] - i["real"]) / i["maxhp"] * 100 for i in items) / len(items), 2) if items else None

    errs = res["agent_error"]
    errs_nko = [e for e in errs if not e["ko"]]
    bias = round(sum((i["pred"] - i["real"]) / i["maxhp"] * 100 for i in errs) / len(errs), 2) if errs else None
    cal = res["ko_calibration"]
    brier = round(sum((c["p_ko"] - (1.0 if c["ko"] else 0.0)) ** 2 for c in cal) / len(cal), 4) if cal else None
    bins = defaultdict(lambda: [0, 0])
    for c in cal:
        b = "0" if c["p_ko"] == 0 else "1" if c["p_ko"] == 1 else "(0,1)"
        bins[b][0] += 1
        bins[b][1] += int(c["ko"])
    summary = {
        "streams": res["streams"],
        "actual_max_hp_vs_card_spread": dict(res["hp_check"]),
        "damage_own_side_exact": dict(res["damage"]["own_exact"]),
        "damage_foe_side_percent": dict(res["damage"]["foe_percent"]),
        "damage_excluded_by_reason": dict(res["damage"]["excluded"]),
        "agent_estimate": {"hits": len(errs), "mean_abs_error_pct_of_max_hp": mae(errs, "pred"),
                           "bias_pct_of_max_hp(pred-real)": bias,
                           "exact_formula_midpoint_mae_pct": mae(errs, "mid"),
                           "non_ko_hits": len(errs_nko), "non_ko_mae_pct": mae(errs_nko, "pred"),
                           "non_ko_bias_pct": round(sum((i["pred"] - i["real"]) / i["maxhp"] * 100 for i in errs_nko)
                                                    / len(errs_nko), 2) if errs_nko else None,
                           "non_ko_exact_midpoint_mae_pct": mae(errs_nko, "mid")},
        "ko_curve": {"hits": len(cal), "brier": brier,
                     "bins": {k: {"n": v[0], "ko_rate": round(v[1] / v[0], 3) if v[0] else None} for k, v in bins.items()}},
        "agent_estimate_by_mechanic": by_mechanic(errs, mae),
        "multi_hit_totals": {"uses": len(res["multihit_error"]), "mae_pct": mae(res["multihit_error"], "pred"),
                             "loaded_dice_uses": sum(1 for e in res["multihit_error"] if e["item"] == "loadeddice"),
                             "loaded_dice_mae_pct": mae([e for e in res["multihit_error"] if e["item"] == "loadeddice"],
                                                        "pred")},
        "turn_order": dict(res["order"]),
        "agent_speed_order": dict(res["agent_order"]),
        "residuals": dict(res["residual"]),
        "other_checks": dict(res["checks"]),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "mechanics_summary.json").write_text(json.dumps(summary, indent=2))
    (out / "damage_outliers.json").write_text(json.dumps(res["damage_outliers"], indent=2))
    (out / "order_violations.json").write_text(json.dumps(res["order_violations"], indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
