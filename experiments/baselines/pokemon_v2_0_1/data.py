"""Static game knowledge: type chart, a compact Pokédex, a compact move list,
and the move/ability "tags" the heuristics care about.

Source and version: hand-written from public Pokédex knowledge (Gen 9
Scarlet/Violet mechanics and base stats, plus classic Mega forms). It is NOT
downloaded from any service and has no licence-restricted content. The
platform may use different data (e.g. a newer game's balance changes), which
is why these tables are only a FALLBACK (priority: server > cache > dex >
default) and every disagreement with server data is logged as a conflict.

Everything here is a *fallback*. Whenever the server sends a fact (a move's
base power, type and category in a battle option, a card's types or stats),
the live value wins. The tables only fill gaps — e.g. a draft card that lists
move names without their power, or an opponent whose stats aren't shown.
"""

from __future__ import annotations

import re
from functools import lru_cache

# --------------------------------------------------------------------------
# Names
# --------------------------------------------------------------------------


@lru_cache(maxsize=65536)
def _norm_str(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def norm(name: object) -> str:
    """'Landorus-Therian' -> 'landorustherian', 'U-turn' -> 'uturn'."""
    return _norm_str(name if isinstance(name, str) else str(name or ""))


TYPES = [
    "normal", "fire", "water", "electric", "grass", "ice", "fighting", "poison", "ground",
    "flying", "psychic", "bug", "rock", "ghost", "dragon", "dark", "steel", "fairy",
]

# attacking type -> {defending type: multiplier}; omitted pairs are 1x.
_CHART: dict[str, dict[str, float]] = {
    "normal": {"rock": .5, "ghost": 0, "steel": .5},
    "fire": {"fire": .5, "water": .5, "grass": 2, "ice": 2, "bug": 2, "rock": .5, "dragon": .5, "steel": 2},
    "water": {"fire": 2, "water": .5, "grass": .5, "ground": 2, "rock": 2, "dragon": .5},
    "electric": {"water": 2, "electric": .5, "grass": .5, "ground": 0, "flying": 2, "dragon": .5},
    "grass": {"fire": .5, "water": 2, "grass": .5, "poison": .5, "ground": 2, "flying": .5, "bug": .5,
              "rock": 2, "dragon": .5, "steel": .5},
    "ice": {"fire": .5, "water": .5, "grass": 2, "ice": .5, "ground": 2, "flying": 2, "dragon": 2, "steel": .5},
    "fighting": {"normal": 2, "ice": 2, "poison": .5, "flying": .5, "psychic": .5, "bug": .5, "rock": 2,
                 "ghost": 0, "dark": 2, "steel": 2, "fairy": .5},
    "poison": {"grass": 2, "poison": .5, "ground": .5, "rock": .5, "ghost": .5, "steel": 0, "fairy": 2},
    "ground": {"fire": 2, "electric": 2, "grass": .5, "poison": 2, "flying": 0, "bug": .5, "rock": 2, "steel": 2},
    "flying": {"electric": .5, "grass": 2, "fighting": 2, "bug": 2, "rock": .5, "steel": .5},
    "psychic": {"fighting": 2, "poison": 2, "psychic": .5, "dark": 0, "steel": .5},
    "bug": {"fire": .5, "grass": 2, "fighting": .5, "poison": .5, "flying": .5, "psychic": 2, "ghost": .5,
            "dark": 2, "steel": .5, "fairy": .5},
    "rock": {"fire": 2, "ice": 2, "fighting": .5, "ground": .5, "flying": 2, "bug": 2, "steel": .5},
    "ghost": {"normal": 0, "psychic": 2, "ghost": 2, "dark": .5},
    "dragon": {"dragon": 2, "steel": .5, "fairy": 0},
    "dark": {"fighting": .5, "psychic": 2, "ghost": 2, "dark": .5, "fairy": .5},
    "steel": {"fire": .5, "water": .5, "electric": .5, "ice": 2, "rock": 2, "steel": .5, "fairy": 2},
    "fairy": {"fire": .5, "fighting": 2, "poison": .5, "dragon": 2, "dark": 2, "steel": .5},
}


def effectiveness(move_type: str, defender_types: list[str], ability: str = "") -> float:
    move_type = norm(move_type)
    mult = 1.0
    for t in defender_types:
        mult *= _CHART.get(move_type, {}).get(norm(t), 1.0)
    ability = norm(ability)
    if mult and ability in ABILITY_IMMUNITY.get(move_type, ()):
        return 0.0
    return mult


# --------------------------------------------------------------------------
# Pokédex: species -> (types, base stats hp/atk/def/spa/spd/spe)
# --------------------------------------------------------------------------

_DEX_TEXT = """
Incineroar|fire/dark|95 115 90 80 90 60
Rillaboom|grass|100 125 90 60 70 85
Amoonguss|grass/poison|114 85 70 85 80 30
Tornadus|flying|79 115 70 125 80 111
Tornadus-Therian|flying|79 100 80 110 90 121
Thundurus|electric/flying|79 115 70 125 80 111
Thundurus-Therian|electric/flying|79 105 70 145 80 101
Landorus|ground/flying|89 125 90 115 80 101
Landorus-Therian|ground/flying|89 145 90 105 80 91
Enamorus|fairy/flying|74 115 70 135 80 106
Urshifu|fighting/dark|100 130 100 63 60 97
Urshifu-Rapid-Strike|fighting/water|100 130 100 63 60 97
Flutter Mane|ghost/fairy|55 55 55 135 135 135
Chi-Yu|dark/fire|55 80 80 135 120 100
Chien-Pao|dark/ice|80 120 80 90 65 135
Ting-Lu|dark/ground|155 110 125 55 80 45
Wo-Chien|dark/grass|85 85 100 95 135 70
Iron Hands|fighting/electric|154 140 108 50 68 50
Iron Bundle|ice/water|56 80 114 124 60 136
Iron Moth|fire/poison|80 70 60 140 110 110
Iron Valiant|fairy/fighting|74 130 90 120 60 116
Iron Treads|ground/steel|90 112 120 72 70 106
Iron Jugulis|dark/flying|94 80 86 122 80 108
Iron Thorns|rock/electric|100 134 110 70 84 72
Iron Crown|steel/psychic|90 72 100 122 108 98
Iron Boulder|rock/psychic|90 120 80 68 108 124
Iron Leaves|grass/psychic|90 130 88 70 108 104
Great Tusk|ground/fighting|115 131 131 53 53 87
Roaring Moon|dragon/dark|105 139 71 55 101 119
Scream Tail|fairy/psychic|115 65 99 65 115 111
Brute Bonnet|grass/dark|111 127 99 79 99 55
Sandy Shocks|electric/ground|85 81 97 121 85 101
Slither Wing|bug/fighting|85 135 79 85 105 81
Raging Bolt|electric/dragon|125 73 91 137 89 75
Gouging Fire|fire/dragon|105 115 121 65 93 91
Walking Wake|water/dragon|99 83 91 125 83 109
Gholdengo|steel/ghost|87 60 95 133 91 84
Kingambit|dark/steel|100 135 120 60 85 50
Annihilape|fighting/ghost|110 115 80 50 90 90
Dragonite|dragon/flying|91 134 95 100 100 80
Garchomp|dragon/ground|108 130 95 80 85 102
Gyarados|water/flying|95 125 79 60 100 81
Arcanine|fire|90 110 80 100 80 95
Arcanine-Hisui|fire/rock|95 115 80 95 80 90
Indeedee-F|psychic/normal|70 55 65 95 105 85
Indeedee|psychic/normal|60 65 55 105 95 95
Hatterene|psychic/fairy|57 90 95 136 103 29
Grimmsnarl|dark/fairy|95 120 65 95 75 60
Whimsicott|grass/fairy|60 67 85 77 75 116
Pelipper|water/flying|60 50 100 95 70 65
Politoed|water|90 75 75 90 100 70
Torkoal|fire|70 85 140 85 70 20
Ninetales|fire|73 76 75 81 100 100
Ninetales-Alola|ice/fairy|73 67 75 81 100 109
Tyranitar|rock/dark|100 134 110 95 100 61
Excadrill|ground/steel|110 135 60 50 65 88
Dondozo|water|150 100 115 65 65 35
Tatsugiri|dragon/water|68 50 60 120 95 82
Palafin|water|100 70 72 53 62 100
Palafin-Hero|water|100 160 97 106 87 100
Baxcalibur|dragon/ice|115 145 92 75 86 87
Armarouge|fire/psychic|85 60 100 125 80 75
Ceruledge|fire/ghost|75 125 80 60 100 85
Gardevoir|psychic/fairy|68 65 65 125 115 80
Farigiraf|normal/psychic|120 90 70 110 70 60
Ursaluna|ground/normal|130 140 105 45 80 50
Ursaluna-Bloodmoon|ground/normal|113 70 120 135 65 52
Ogerpon|grass|80 120 84 60 96 110
Ogerpon-Wellspring|grass/water|80 120 84 60 96 110
Ogerpon-Hearthflame|grass/fire|80 120 84 60 96 110
Ogerpon-Cornerstone|grass/rock|80 120 84 60 96 110
Sinistcha|grass/ghost|71 60 106 121 80 70
Porygon2|normal|85 80 90 105 95 60
Cresselia|psychic|120 70 110 75 120 85
Volcarona|bug/fire|85 60 65 135 105 100
Talonflame|fire/flying|78 81 71 74 69 126
Kommo-o|dragon/fighting|75 110 125 100 105 85
Hydreigon|dark/dragon|92 105 90 125 90 98
Salamence|dragon/flying|95 135 80 110 80 100
Metagross|steel/psychic|80 135 130 95 90 70
Mimikyu|ghost/fairy|55 90 80 50 105 96
Togekiss|fairy/flying|85 50 95 120 115 80
Sylveon|fairy|95 65 65 110 130 60
Clefairy|fairy|70 45 48 60 65 35
Clefable|fairy|95 70 73 95 90 60
Lilligant-Hisui|grass/fighting|70 105 75 50 75 105
Maushold|normal|74 75 70 65 75 111
Meowscarada|grass/dark|76 110 70 81 70 123
Skeledirge|fire/ghost|104 75 100 110 75 66
Quaquaval|water/fighting|85 120 80 85 75 85
Kingdra|water/dragon|75 95 95 95 95 85
Basculegion|water/ghost|120 112 65 80 75 78
Basculegion-F|water/ghost|120 92 65 100 75 78
Abomasnow|grass/ice|90 92 75 92 85 60
Glimmora|rock/poison|83 55 90 130 81 86
Dragapult|dragon/ghost|88 120 75 100 75 142
Zapdos|electric/flying|90 90 85 125 90 100
Moltres|fire/flying|90 100 90 125 85 90
Articuno|ice/flying|90 85 100 95 125 85
Regieleki|electric|80 100 50 100 50 200
Regidrago|dragon|200 100 50 100 50 80
Heatran|fire/steel|91 90 106 130 106 77
Rotom-Wash|electric/water|50 65 107 105 107 86
Rotom-Heat|electric/fire|50 65 107 105 107 86
Scizor|bug/steel|70 130 100 55 80 65
Corviknight|flying/steel|98 87 105 53 85 67
Gastrodon|water/ground|111 83 68 92 82 39
Hitmontop|fighting|50 95 95 35 110 70
Weezing-Galar|poison/fairy|65 90 120 85 70 60
Mamoswine|ice/ground|110 130 80 70 60 80
Kilowattrel|electric/flying|70 70 60 105 60 125
Pawmot|electric/fighting|70 115 70 70 60 105
Garganacl|rock|100 100 130 45 90 35
Tinkaton|fairy/steel|85 75 77 70 105 94
Espathra|psychic|95 60 60 101 60 105
Oranguru|normal/psychic|90 60 80 90 110 60
Smeargle|normal|55 20 35 20 45 75
Chandelure|ghost/fire|60 55 90 145 90 80
Typhlosion-Hisui|fire/ghost|73 84 78 119 85 95
Goodra|dragon|90 100 70 110 150 80
Gengar|ghost/poison|60 65 60 130 75 110
Sneasler|fighting/poison|80 130 60 40 80 120
Archaludon|steel/dragon|90 105 130 125 65 85
Charizard|fire/flying|78 84 78 109 85 100
Venusaur|grass/poison|80 82 83 100 100 80
Blastoise|water|79 83 100 85 105 78
Kangaskhan|normal|105 95 80 40 80 90
Aerodactyl|rock/flying|80 105 65 60 75 130
Milotic|water|95 60 79 100 125 81
Sableye|dark/ghost|50 75 75 65 65 50
Hippowdon|ground|108 112 118 68 72 47
Snorlax|normal|160 110 65 65 110 30
Primarina|water/fairy|80 74 74 126 116 60
Azumarill|water/fairy|100 50 80 60 80 50
Lucario|fighting/steel|70 110 70 115 70 90
Scrafty|dark/fighting|65 90 115 45 115 58
Murkrow|dark/flying|60 85 42 85 42 91
Dusclops|ghost|40 70 130 60 130 25
Bronzong|steel/psychic|67 89 116 79 116 33
Hariyama|fighting|144 120 60 40 60 50
Medicham|fighting/psychic|60 60 75 60 75 80
Raichu|electric|60 90 55 90 80 110
Pikachu|electric|35 55 40 50 50 90
Jumpluff|grass/flying|75 55 70 55 95 110
Volbeat|bug|65 73 75 47 85 85
Illumise|bug|65 47 75 73 85 85
Pincurchin|electric|48 101 95 91 85 15
Lapras|water/ice|130 85 80 85 95 60
Electivire|electric|75 123 67 95 85 95
Magmortar|fire|75 95 67 125 95 83
Mewtwo|psychic|106 110 90 154 90 130
Kyogre|water|100 100 90 150 140 90
Groudon|ground|100 150 140 100 90 90
Rayquaza|dragon/flying|105 150 90 150 90 95
Zacian|fairy|92 120 115 80 115 138
Zacian-Crowned|fairy/steel|92 150 115 80 115 148
Zamazenta-Crowned|fighting/steel|92 120 140 80 140 128
Calyrex-Shadow|psychic/ghost|100 85 80 165 100 150
Calyrex-Ice|psychic/ice|100 165 150 85 130 50
Miraidon|electric/dragon|100 85 100 135 115 135
Koraidon|fighting/dragon|100 135 115 85 100 135
Lunala|psychic/ghost|137 113 89 137 107 97
Solgaleo|psychic/steel|137 137 107 113 89 97
Eternatus|poison/dragon|140 85 95 145 95 130
Terapagos|normal|90 65 85 65 85 60
Ho-Oh|fire/flying|106 130 90 110 154 90
Lugia|psychic/flying|106 90 130 90 154 110
Necrozma-Dusk-Mane|psychic/steel|97 157 127 113 109 77
Kyurem|dragon/ice|125 130 90 130 90 95
Latios|dragon/psychic|80 90 80 130 110 110
Latias|dragon/psychic|80 80 90 110 130 110
Heatmor|fire|85 97 66 105 66 65
Pecharunt|poison/ghost|88 88 160 88 88 88
Okidogi|poison/fighting|88 128 115 58 86 80
Munkidori|poison/psychic|88 75 66 130 90 106
Fezandipiti|poison/fairy|88 91 82 70 125 99
Hydrapple|grass/dragon|106 80 110 120 80 44
Dipplin|grass/dragon|80 80 110 95 80 40
Cinderace|fire|80 116 75 65 75 119
Inteleon|water|70 85 65 125 65 120
Greninja|water/dark|72 95 67 103 71 122
Lycanroc-Dusk|rock|75 117 65 55 65 110
Toxapex|poison/water|50 63 152 53 142 35
Ferrothorn|grass/steel|74 94 131 54 116 20
Gothitelle|psychic|70 55 95 95 110 65
Reuniclus|psychic|110 65 75 125 85 30
Conkeldurr|fighting|105 140 95 55 65 45
Mienshao|fighting|65 125 60 95 60 105
Braviary-Hisui|psychic/flying|110 83 70 112 70 65
Kleavor|bug/rock|70 135 95 45 70 85
Overqwil|dark/poison|85 115 95 65 65 85
Glimmet|rock/poison|48 35 42 105 60 60
Cyclizar|dragon/normal|70 95 65 85 65 121
Orthworm|steel|70 85 145 60 55 65
Houndstone|ghost|72 101 100 50 97 68
Lokix|bug/dark|71 102 78 52 55 92
Bellibolt|electric|109 64 91 103 83 45
Revavroom|steel/poison|80 119 90 54 67 90
Clodsire|poison/ground|130 75 60 45 100 20
Dachsbun|fairy|57 80 115 50 80 95
Magnezone|electric/steel|70 70 115 130 90 60
Electrode-Hisui|electric/grass|60 50 70 80 80 150
Goodra-Hisui|steel/dragon|80 100 100 110 150 60
Samurott-Hisui|water/dark|90 108 80 100 65 85
Zoroark-Hisui|normal/ghost|55 100 60 125 60 110
Ambipom|normal|75 100 66 60 66 115
Mismagius|ghost|60 60 60 105 105 105
Froslass|ice/ghost|70 80 70 80 70 110
Weavile|dark/ice|70 120 65 45 85 125
Rhyperior|ground/rock|115 140 130 55 55 40
Camerupt|fire/ground|70 100 70 105 75 40
Vaporeon|water|130 65 60 110 95 65
Jolteon|electric|65 65 60 110 95 130
Flareon|fire|65 130 60 95 110 65
Espeon|psychic|65 65 60 130 95 110
Umbreon|dark|95 65 110 60 130 65
Leafeon|grass|65 110 130 60 65 95
Glaceon|ice|65 60 110 130 95 65
Dragalge|poison/dragon|65 75 90 97 123 44
Clawitzer|water|71 73 88 120 89 59
Golurk|ground/ghost|89 124 80 55 80 55
Polteageist|ghost|60 65 65 134 114 70
Alcremie|fairy|65 60 75 110 121 64
Toxtricity|electric/poison|75 98 70 114 70 75
Copperajah|steel|122 130 69 80 69 30
Dracovish|water/dragon|90 90 100 70 80 75
Morpeko|electric/dark|58 95 58 70 58 97
Eiscue|ice|75 80 110 65 90 50
Charizard-Mega-Y|fire/flying|78 104 78 159 115 100
Charizard-Mega-X|fire/dragon|78 130 111 130 85 100
Gengar-Mega|ghost/poison|60 65 80 170 95 130
Kangaskhan-Mega|normal|105 125 100 60 100 100
Metagross-Mega|steel/psychic|80 145 150 105 110 110
Salamence-Mega|dragon/flying|95 145 130 120 90 120
Gardevoir-Mega|psychic/fairy|68 85 65 165 135 100
Tyranitar-Mega|rock/dark|100 164 150 95 120 71
Garchomp-Mega|dragon/ground|108 170 115 120 95 92
Venusaur-Mega|grass/poison|80 100 123 122 120 80
Blastoise-Mega|water|79 103 120 135 115 78
Lucario-Mega|fighting/steel|70 145 88 140 70 112
Aerodactyl-Mega|rock/flying|80 135 85 70 95 150
Scizor-Mega|bug/steel|70 150 140 65 100 75
Gyarados-Mega|water/dark|95 155 109 70 130 81
Banette-Mega|ghost|64 165 75 93 83 75
Medicham-Mega|fighting/psychic|60 100 85 80 85 100
"""

# species -> {"types": [...], "stats": {"hp":..,"atk":..,"def":..,"spa":..,"spd":..,"spe":..}}
DEX: dict[str, dict] = {}
for _line in _DEX_TEXT.strip().splitlines():
    _name, _types, _stats = _line.split("|")
    _hp, _atk, _def, _spa, _spd, _spe = (int(x) for x in _stats.split())
    DEX[norm(_name)] = {
        "name": _name,
        "types": _types.split("/"),
        "stats": {"hp": _hp, "atk": _atk, "def": _def, "spa": _spa, "spd": _spd, "spe": _spe},
    }
# Common aliases the server might use.
for _alias, _real in {
    "urshifusinglestrike": "urshifu", "landorust": "landorustherian", "tornadust": "tornadustherian",
    "thundurust": "thundurustherian", "indeedeef": "indeedeef", "indeedeem": "indeedee",
    "ogerponteal": "ogerpon", "basculegionm": "basculegion", "rotomw": "rotomwash", "rotomh": "rotomheat",
    "ninetalesalolan": "ninetalesalola", "arcaninehisuian": "arcaninehisui", "calyrexshadowrider": "calyrexshadow",
    "calyrexicerider": "calyrexice", "zaciancrowned": "zaciancrowned", "palafinhero": "palafinhero",
}.items():
    if _real in DEX:
        DEX.setdefault(_alias, DEX[_real])


def dex_lookup(species: object) -> dict | None:
    key = norm(species)
    if key in DEX:
        return DEX[key]
    # 'Ogerpon-Wellspring-Tera' -> try progressively shorter prefixes.
    parts = re.split(r"[-\s]", str(species or ""))
    for i in range(len(parts) - 1, 0, -1):
        key = norm("".join(parts[:i]))
        if key in DEX:
            return DEX[key]
    return None


# --------------------------------------------------------------------------
# Moves: name -> (type, category, base power, accuracy)
# Used only when the server doesn't hand us these numbers (e.g. draft cards).
# --------------------------------------------------------------------------

_MOVES_TEXT = """
fakeout normal physical 40 100
extremespeed normal physical 80 100
doubleedge normal physical 120 100
bodyslam normal physical 85 100
facade normal physical 70 100
hypervoice normal special 90 100
boomburst normal special 140 100
terablast normal special 80 100
populationbomb normal physical 20 90
lastrespects ghost physical 50 100
ragefist ghost physical 50 100
flareblitz fire physical 120 100
heatwave fire special 95 90
flamethrower fire special 90 100
overheat fire special 130 90
fireblast fire special 110 85
eruption fire special 150 100
flamecharge fire physical 50 100
firefang fire physical 65 95
firepunch fire physical 75 100
bitterblade fire physical 90 100
armorcannon fire special 120 100
torchsong fire special 80 100
temperflare fire physical 75 100
ragingfury fire physical 120 100
blazekick fire physical 85 90
lavaplume fire special 80 100
sacredfire fire physical 100 95
mysticalfire fire special 75 100
willowisp fire status 0 85
hydropump water special 110 80
surf water special 90 100
muddywater water special 90 85
waterspout water special 150 100
liquidation water physical 85 100
wavecrash water physical 120 100
aquajet water physical 40 100
jetpunch water physical 60 100
surgingstrikes water physical 25 100
scald water special 80 100
hydrosteam water special 80 100
flipturn water physical 60 100
waterfall water physical 80 100
originpulse water special 110 85
thunderbolt electric special 90 100
thunder electric special 110 70
discharge electric special 80 100
voltswitch electric special 70 100
wildcharge electric physical 90 100
thunderpunch electric physical 75 100
electroweb electric special 55 95
thunderclap electric special 70 100
risingvoltage electric special 70 100
electrodrift electric special 100 100
wildboltstorm electric special 100 80
nuzzle electric physical 20 100
supercellslam electric physical 100 95
thunderwave electric status 0 90
woodhammer grass physical 120 100
grassyglide grass physical 55 100
leafstorm grass special 130 90
energyball grass special 90 100
gigadrain grass special 75 100
pollenpuff bug special 90 100
seedbomb grass physical 80 100
powerwhip grass physical 120 85
ivycudgel grass physical 100 100
hornleech grass physical 75 100
flowertrick grass physical 70 100
solarbeam grass special 120 100
bulletseed grass physical 25 100
matchagotcha grass special 80 90
leafblade grass physical 90 100
spore grass status 0 100
protect normal status 0 100
detect fighting status 0 100
spikyshield grass status 0 100
kingsshield steel status 0 100
banefulbunker poison status 0 100
silktrap bug status 0 100
burningbulwark fire status 0 100
followme normal status 0 100
ragepowder bug status 0 100
helpinghand normal status 0 100
wideguard rock status 0 100
quickguard fighting status 0 100
swordsdance normal status 0 100
nastyplot dark status 0 100
calmmind psychic status 0 100
dragondance dragon status 0 100
bulkup fighting status 0 100
quiverdance bug status 0 100
shellsmash normal status 0 100
bellydrum normal status 0 100
irondefense steel status 0 100
recover normal status 0 100
roost flying status 0 100
slackoff normal status 0 100
moonlight fairy status 0 100
strengthsap grass status 0 100
reflect psychic status 0 100
lightscreen psychic status 0 100
auroraveil ice status 0 100
taunt dark status 0 100
encore normal status 0 100
yawn normal status 0 100
haze ice status 0 100
afteryou normal status 0 100
allyswitch psychic status 0 100
imprison psychic status 0 100
sunnyday fire status 0 100
raindance water status 0 100
snowscape ice status 0 100
sandstorm rock status 0 100
chillyreception ice status 0 100
glare normal status 0 100
stunspore grass status 0 100
hypnosis psychic status 0 60
lovelykiss normal status 0 75
charm fairy status 0 100
faketears dark status 0 100
nobleroar normal status 0 100
coaching fighting status 0 100
decorate fairy status 0 100
lifedew water status 0 100
sleeppowder grass status 0 75
icebeam ice special 90 100
blizzard ice special 110 70
icywind ice special 55 95
iceshard ice physical 40 100
iciclecrash ice physical 85 90
iciclespear ice physical 25 100
tripleaxel ice physical 20 90
glaciallance ice physical 120 100
freezedry ice special 70 100
icespinner ice physical 80 100
icepunch ice physical 75 100
closecombat fighting physical 120 100
drainpunch fighting physical 75 100
machpunch fighting physical 40 100
lowkick fighting physical 80 100
superpower fighting physical 120 100
aurasphere fighting special 80 100
focusblast fighting special 120 70
vacuumwave fighting special 40 100
wickedblow dark physical 75 100
bodypress fighting physical 80 100
drainpunch fighting physical 75 100
sacredsword fighting physical 90 100
collisioncourse fighting physical 100 100
axekick fighting physical 120 90
aquastep water physical 80 100
upperhand fighting physical 65 100
sludgebomb poison special 90 100
sludgewave poison special 95 100
gunkshot poison physical 120 80
poisonjab poison physical 80 100
clearsmog poison special 50 100
direclaw poison physical 80 100
malignantchain poison special 100 100
earthquake ground physical 100 100
highhorsepower ground physical 95 95
earthpower ground special 90 100
headlongrush ground physical 120 100
stompingtantrum ground physical 75 100
bulldoze ground physical 60 100
precipiceblades ground physical 120 85
sandsearstorm ground special 100 80
scorchingsands ground special 70 100
thousandarrows ground physical 90 100
bravebird flying physical 120 100
hurricane flying special 110 70
airslash flying special 75 95
bleakwindstorm flying special 100 80
acrobatics flying physical 55 100
dualwingbeat flying physical 40 90
tailwind flying status 0 100
psychic psychic special 90 100
psyshock psychic special 80 100
expandingforce psychic special 80 100
psychicnoise psychic special 75 100
zenheadbutt psychic physical 80 90
futuresight psychic special 120 100
storedpower psychic special 20 100
luminacrash psychic special 80 100
trickroom psychic status 0 100
uturn bug physical 70 100
xscissor bug physical 80 100
bugbuzz bug special 90 100
firstimpression bug physical 90 100
leechlife bug physical 80 100
lunge bug physical 80 100
rockslide rock physical 75 90
stoneedge rock physical 100 80
powergem rock special 80 100
meteorbeam rock special 120 90
headsmash rock physical 150 80
accelerock rock physical 40 100
saltcure rock physical 40 100
diamondstorm rock physical 100 95
stoneaxe rock physical 65 90
shadowball ghost special 80 100
shadowsneak ghost physical 40 100
poltergeist ghost physical 110 90
phantomforce ghost physical 90 100
moongeistbeam ghost special 100 100
astralbarrage ghost special 120 100
shadowclaw ghost physical 70 100
hex ghost special 65 100
bittermalice ghost special 75 100
dracometeor dragon special 130 90
dragonpulse dragon special 85 100
dragonclaw dragon physical 80 100
outrage dragon physical 120 100
scaleshot dragon physical 25 90
glaiverush dragon physical 120 100
dragondarts dragon physical 50 100
breakingswipe dragon physical 60 100
dragonenergy dragon special 150 100
dynamaxcannon dragon special 100 100
clangingscales dragon special 110 100
ficklebeam dragon special 80 100
electroshot electric special 130 100
knockoff dark physical 65 100
suckerpunch dark physical 70 100
darkpulse dark special 80 100
crunch dark physical 80 100
throatchop dark physical 80 100
foulplay dark physical 95 100
snarl dark special 55 95
kowtowcleave dark physical 85 100
ruination dark special 1 90
nightdaze dark special 85 95
partingshot dark status 0 100
flashcannon steel special 80 100
ironhead steel physical 80 100
makeitrain steel special 120 100
bulletpunch steel physical 40 100
heavyslam steel physical 80 100
gigatonhammer steel physical 160 100
steelbeam steel special 140 95
meteormash steel physical 90 90
behemothblade steel physical 100 100
behemothbash steel physical 100 100
spiritbreak fairy physical 75 100
moonblast fairy special 95 100
dazzlinggleam fairy special 80 100
playrough fairy physical 90 90
drainingkiss fairy special 50 100
mistyexplosion fairy special 100 100
alluringvoice fairy special 80 100
springtidestorm fairy special 100 80
"""

MOVE_DB: dict[str, dict] = {}
for _line in _MOVES_TEXT.strip().splitlines():
    _bits = _line.split()
    if len(_bits) != 5:
        continue
    _n, _t, _c, _bp, _acc = _bits
    MOVE_DB[norm(_n)] = {"type": _t, "category": _c, "base_power": int(_bp), "accuracy": int(_acc)}

# --------------------------------------------------------------------------
# Move tags
# --------------------------------------------------------------------------

PROTECT = {"protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap", "burningbulwark",
           "obstruct", "maxguard"}
FAKE_OUT = {"fakeout"}
FIRST_TURN_ONLY = {"fakeout", "firstimpression", "matblock"}

# Hits both foes (spread, x0.75).
SPREAD_FOES = {
    "rockslide", "heatwave", "dazzlinggleam", "hypervoice", "blizzard", "icywind", "snarl", "electroweb",
    "muddywater", "eruption", "waterspout", "makeitrain", "bleakwindstorm", "sandsearstorm", "wildboltstorm",
    "springtidestorm", "glaciallance", "astralbarrage", "aircutter", "breakingswipe", "strugglebug",
    "matchagotcha", "originpulse", "precipiceblades", "dragonenergy", "overdrive", "razorleaf", "diamondstorm",
    "mortalspin", "thousandarrows", "thousandwaves", "acidspray", "alluringvoice", "chillingwater",
}
# Hits both foes AND your ally.
SPREAD_ALL = {
    "earthquake", "surf", "discharge", "bulldoze", "lavaplume", "sludgewave", "boomburst", "petalblizzard",
    "magnitude", "explosion", "selfdestruct", "mistyexplosion", "parabolicharge", "searingshot", "teeterdance",
}

PRIORITY = {
    "fakeout": 3, "extremespeed": 2, "firstimpression": 2, "feint": 2, "aquajet": 1, "bulletpunch": 1,
    "iceshard": 1, "machpunch": 1, "quickattack": 1, "suckerpunch": 1, "shadowsneak": 1, "vacuumwave": 1,
    "accelerock": 1, "jetpunch": 1, "thunderclap": 1, "upperhand": 3, "grassyglide": 0,
}

SPEED_DROP = {"icywind", "electroweb", "bulldoze", "rocktomb", "scaryface", "lowsweep", "mudshot"}
TAILWIND = {"tailwind"}
TRICK_ROOM = {"trickroom"}
REDIRECT = {"followme", "ragepowder", "spotlight"}
HELPING_HAND = {"helpinghand"}
SLEEP = {"spore": 100, "sleeppowder": 75, "hypnosis": 60, "lovelykiss": 75, "darkvoid": 50, "yawn": 100}
POWDER = {"spore", "sleeppowder", "ragepowder", "stunspore", "poisonpowder"}
BURN = {"willowisp"}
PARALYZE = {"thunderwave", "glare", "stunspore"}
SETUP = {"swordsdance", "nastyplot", "calmmind", "dragondance", "bulkup", "quiverdance", "shellsmash", "bellydrum",
         "coil", "irondefense", "agility", "victorydance", "tidyup", "shiftgear", "geomancy", "growth",
         "takeheart", "filletaway", "clangoroussoul", "noretreat", "workup", "honeclaws", "curse", "cosmicpower"}
HEAL = {"recover", "roost", "slackoff", "softboiled", "moonlight", "morningsun", "synthesis", "strengthsap",
        "shoreup", "lifedew", "milkdrink", "junglehealing", "lunarblessing"}
SCREENS = {"reflect", "lightscreen", "auroraveil"}
WIDE_GUARD = {"wideguard", "quickguard"}
FIELD = {"sunnyday", "raindance", "sandstorm", "snowscape", "chillyreception", "grassyterrain",
         "psychicterrain", "electricterrain", "mistyterrain"}
DEBUFF = {"partingshot", "nobleroar", "charm", "faketears", "screech", "metalsound", "featherdance",
          "eerieimpulse", "taunt", "encore", "imprison", "spiritbreak", "lunge", "snarl", "tickle", "memento"}
SPEED_SUPPORT = {"afteryou", "quash", "allyswitch", "skillswap", "haze", "clearsmog", "roar", "whirlwind",
                 "instruct", "coaching", "decorate", "lifedew", "pollenpuff"}
SELF_KO = {"explosion", "selfdestruct", "mistyexplosion", "memento", "finalgambit", "healingwish"}
RECHARGE_OR_CHARGE = {"hyperbeam", "gigaimpact", "solarbeam", "solarblade", "meteorbeam", "skyattack",
                      "freezeshock", "iceburn", "geomancy", "prismaticlaser", "electroshot"}
PIVOT = {"uturn", "voltswitch", "flipturn", "partingshot", "teleport", "chillyreception", "shedtail"}
ALWAYS_CRIT = {"wickedblow", "surgingstrikes", "flowertrick", "frostbreath", "stormthrow"}
# Average number of hits for multi-hit moves (when the server lists per-hit power).
MULTI_HIT = {
    "surgingstrikes": 3, "dualwingbeat": 2, "doublehit": 2, "dragondarts": 2, "twinbeam": 2, "doubleironbash": 2,
    "bonemerang": 2, "tachyoncutter": 2, "doublekick": 2, "geargrind": 2, "dualchop": 2, "bulletseed": 3.1,
    "rockblast": 3.1, "iciclespear": 3.1, "scaleshot": 3.1, "tailslap": 3.1, "pinmissile": 3.1,
    "watershuriken": 3.1, "populationbomb": 5.5, "tripleaxel": 4.7, "tripledive": 3,
}
# Moves whose power varies; a typical value when the server sends 0/None.
VARIABLE_POWER = {
    "lowkick": 80, "grassknot": 80, "heavyslam": 80, "heatcrash": 80, "gyroball": 80, "electroball": 80,
    "foulplay": 95, "bodypress": 80, "lastrespects": 75, "ragefist": 75, "terablast": 80, "weatherball": 75,
    "hardpress": 80, "crushgrip": 90, "storedpower": 40, "punishment": 60, "hex": 80, "acrobatics": 90,
    "eruption": 150, "waterspout": 150, "dragonenergy": 150, "facade": 70,
}
FIXED_DAMAGE = {"seismictoss": 50, "nightshade": 50}  # HP points at level 50
HALF_HP = {"superfang", "ruination", "naturesmadness"}

# Abilities.
ABILITY_IMMUNITY = {
    "ground": {"levitate", "eartheater"},
    "water": {"waterabsorb", "stormdrain", "dryskin"},
    "electric": {"voltabsorb", "lightningrod", "motordrive"},
    "fire": {"flashfire", "wellbakedbody"},
    "grass": {"sapsipper"},
}

INTIMIDATE_SPECIES = {"incineroar", "landorustherian", "gyarados", "arcanine", "arcaninehisui", "salamence",
                      "hitmontop", "scrafty", "kommoo", "staraptor", "mawile", "krookodile", "masquerain"}
PRANKSTER_SPECIES = {"whimsicott", "tornadus", "thundurus", "grimmsnarl", "sableye", "murkrow", "volbeat",
                     "illumise", "klefki", "meowstic", "liepard"}
LEVITATE_SPECIES = {"rotomwash", "rotomheat", "hydreigon", "cresselia", "latios", "latias", "bronzong",
                    "mismagius", "vikavolt", "flygon", "weezinggalar", "eelektross"}

# Strong-in-doubles species (a small nudge during the draft; stats and tags do most of the work).
META_BONUS = {
    "incineroar": 18, "rillaboom": 16, "amoonguss": 14, "fluttermane": 18, "urshifurapidstrike": 16,
    "urshifu": 15, "landorustherian": 15, "tornadus": 14, "chiyu": 14, "chienpao": 12, "ironhands": 13,
    "ogerponwellspring": 15, "ogerponhearthflame": 14, "ogerponcornerstone": 13, "ogerpon": 10,
    "kingambit": 11, "gholdengo": 13, "ragingbolt": 13, "calyrexshadow": 20, "calyrexice": 17,
    "miraidon": 20, "koraidon": 18, "zaciancrowned": 20, "kyogre": 18, "groudon": 17, "terapagos": 14,
    "indeedeef": 10, "farigiraf": 11, "whimsicott": 11, "grimmsnarl": 9, "dondozo": 6, "tatsugiri": 6,
    "ursalunabloodmoon": 12, "ursaluna": 11, "palafinhero": 12, "dragonite": 11, "archaludon": 13,
    "sinistcha": 12, "pelipper": 6, "porygon2": 9, "cresselia": 9, "annihilape": 10, "ironbundle": 10,
    "ironvaliant": 9, "ironjugulis": 8, "ironcrown": 9, "ironboulder": 9, "walkingwake": 9,
    "gougingfire": 9, "baxcalibur": 8, "garchomp": 8, "talonflame": 7, "maushold": 9, "hatterene": 8,
    "tingLu": 8, "tinglu": 8, "weezinggalar": 7, "lunala": 15, "eternatus": 15, "rayquaza": 16,
    "mewtwo": 14, "hooh": 14, "lugia": 12, "zamazentacrowned": 15, "necrozmaduskmane": 14,
    "charizardmegay": 14, "gengarmega": 13, "kangaskhanmega": 14, "metagrossmega": 13,
    "salamencemega": 13, "gardevoirmega": 12, "tyranitarmega": 12, "garchompmega": 12,
}


# Abilities / items whose effects engine.py actually models. Anything else is
# logged once as "unmodelled" so we know which mechanics we're ignoring.
MODELLED_ABILITIES = {
    "intimidate", "prankster", "levitate", "eartheater", "waterabsorb", "stormdrain", "dryskin", "voltabsorb",
    "lightningrod", "motordrive", "flashfire", "wellbakedbody", "sapsipper", "hugepower", "purepower",
    "adaptability", "multiscale", "shadowshield", "filter", "solidrock", "prismarmor", "thickfat", "furcoat",
    "guts", "innerfocus", "armortail", "dazzling", "queenlymajesty", "drought", "drizzle", "orichalcumpulse",
    "hadronengine", "sandstream", "snowwarning", "grassysurge", "psychicsurge", "electricsurge", "mistysurge",
    "overcoat", "regenerator", "unaware", "sturdy",
}
MODELLED_ITEMS = {
    "choiceband", "choicespecs", "choicescarf", "lifeorb", "expertbelt", "assaultvest", "airballoon",
    "focussash", "sitrusberry", "leftovers", "safetygoggles", "covertcloak", "clearamulet", "boosterenergy",
    "charcoal", "mysticwater", "magnet", "miracleseed", "nevermeltice", "blackbelt", "poisonbarb", "softsand",
    "sharpbeak", "twistedspoon", "silverpowder", "hardstone", "spelltag", "dragonfang", "blackglasses",
    "metalcoat", "fairyfeather", "silkscarf",
}
