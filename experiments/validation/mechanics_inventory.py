"""Inventory of abilities / items the engine does not (fully) model, as seen in real logs (read-only).

    python -m experiments.validation.mechanics_inventory logs/pokemon

For each one: decisions in which a holder was on the field, battles, and how often the
Showdown protocol shows it acting. Uses agent.pokemon.data.MODELLED_* / PARTIAL, so run it
with the agent version you want to audit.
"""
import json, sys, glob, re, collections
from agent.pokemon import data
from agent.pokemon.data import norm

files = sorted(glob.glob((sys.argv[1] if len(sys.argv) > 1 else "logs/pokemon") + "/*.jsonl"))
cards = {}            # species -> (ability, item) from draft cards (public info)
battles = {}          # battle_tag -> final protocol log
exposure = collections.Counter()   # mechanic -> decisions where a holder was active (either side)
matches = collections.defaultdict(set)
holders = collections.defaultdict(set)
for f in files:
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        o = r.get("observation") or {}
        for c in o.get("available_cards") or []:
            cards[norm(c.get("species", ""))] = (norm(c.get("ability") or ""), norm(c.get("item") or ""))
        for side in ("your_roster", "opponent_roster"):
            for c in o.get(side) or []:
                sp = norm(c.get("species", ""))
                ab, it = norm(c.get("ability") or ""), norm(c.get("item") or "")
                if sp and (ab or it) and it != "unknownitem":
                    cards.setdefault(sp, (ab, it))
        if r.get("phase") != "battle" and "battle_tag" not in o:
            continue
        tag = o.get("battle_tag")
        if not tag:
            continue
        if o.get("protocol_log"):
            if len(o["protocol_log"]) > len(battles.get(tag, [])):
                battles[tag] = o["protocol_log"]
        actives = []
        for key in ("team", "opponent_team"):
            for ident, m in (o.get(key) or {}).items():
                if m.get("active"):
                    actives.append(norm(m.get("species", "")))
        if not actives:
            for key in ("active_pokemon", "opponent_active_pokemon"):
                v = o.get(key)
                for m in (v if isinstance(v, list) else [v] if isinstance(v, dict) else []):
                    if isinstance(m, dict):
                        actives.append(norm(m.get("species", "")))
        for sp in set(actives):
            ab, it = cards.get(sp, ("", ""))
            for kind, x, known in (("ability", ab, data.MODELLED_ABILITIES), ("item", it, data.MODELLED_ITEMS)):
                if x and (x not in known or x in data.PARTIAL):
                    exposure[(kind, x)] += 1
                    matches[(kind, x)].add(tag)
                    holders[(kind, x)].add(sp)

acts = collections.Counter()
for tag, log in battles.items():
    for l in log:
        for m in re.finditer(r"\[from\] (ability|item): ([^|\[]+)", l):
            acts[(m.group(1), norm(m.group(2)))] += 1
        p = l.split("|")
        if len(p) > 3 and p[1] == "-ability":
            acts[("ability", norm(p[3]))] += 1
        if len(p) > 3 and p[1] in ("-item", "-enditem"):
            acts[("item", norm(p[3]))] += 1
        if len(p) > 3 and p[1] == "-activate" and ("ability:" in p[3] or "item:" in p[3]):
            k, v = p[3].split(":", 1)
            acts[(k.strip(), norm(v))] += 1
        if len(p) > 2 and p[1] == "-start" and len(p) > 3 and p[3].startswith(("protosynthesis", "quarkdrive")):
            acts[("ability", norm(p[3][:14] if p[3].startswith("proto") else "quarkdrive"))] += 1

keys = set(exposure) | {k for k in acts if (k[0] == "ability" and k[1] not in data.MODELLED_ABILITIES) or (k[0] == "item" and k[1] not in data.MODELLED_ITEMS)}
keys = {k for k in keys if k[1] not in (data.MODELLED_ABILITIES if k[0] == "ability" else data.MODELLED_ITEMS) or k[1] in data.PARTIAL}
rows = sorted(keys, key=lambda k: -exposure[k])
print(f"battles={len(battles)} files={len(files)}")
print(f"{'kind':8}{'mechanic':22}{'active_decisions':>17}{'battles':>8}{'log_events':>11}  holders")
for k in rows:
    print(f"{k[0]:8}{k[1]:22}{exposure[k]:>17}{len(matches[k]):>8}{acts[k]:>11}  {','.join(sorted(holders[k]))}")
