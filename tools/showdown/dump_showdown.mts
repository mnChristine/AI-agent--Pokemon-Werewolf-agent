// Dump the Pokemon Showdown data/ tables the Pokemon agent needs to compact JSON.
// Run from the root of a Pokemon Showdown checkout (Node >= 22.6):
//   node --experimental-strip-types --no-warnings dump_showdown.mts <output dir>
// Function-valued fields (event handlers) cannot be serialised; their NAMES are
// kept in "callbacks" so the agent can tell e.g. which moves have variable power.
import { Pokedex } from './data/pokedex.ts';
import { Moves } from './data/moves.ts';
import { Abilities } from './data/abilities.ts';
import { Items } from './data/items.ts';
import { TypeChart } from './data/typechart.ts';
import { Natures } from './data/natures.ts';
import { FormatsData } from './data/formats-data.ts';
import { Aliases } from './data/aliases.ts';
import { writeFileSync } from 'fs';
import { join } from 'path';

const out = process.argv[2] || '.';

function pick(src: any, keys: string[]) {
  const o: any = {};
  for (const k of keys) if (src[k] !== undefined && typeof src[k] !== 'function') o[k] = src[k];
  const cbs = Object.keys(src).filter(k => typeof src[k] === 'function');
  if (cbs.length) o.callbacks = cbs.sort();
  return JSON.parse(JSON.stringify(o));
}
function table(t: any, keys: string[]) {
  const o: any = {};
  for (const id of Object.keys(t)) o[id] = pick(t[id], keys);
  return o;
}
const write = (name: string, data: any) => writeFileSync(join(out, name + '.json'), JSON.stringify(data));

write('pokedex', table(Pokedex, ['num', 'name', 'baseSpecies', 'forme', 'types', 'baseStats', 'abilities',
  'weightkg', 'otherFormes', 'requiredItem', 'evos', 'prevo', 'nfe', 'isNonstandard']));
write('moves', table(Moves, ['num', 'name', 'type', 'category', 'basePower', 'accuracy', 'priority', 'pp',
  'noPPBoosts', 'target', 'flags', 'secondary', 'secondaries', 'self', 'boosts', 'drain', 'recoil', 'multihit',
  'multiaccuracy', 'status', 'volatileStatus', 'sideCondition', 'slotCondition', 'weather', 'terrain',
  'pseudoWeather', 'willCrit', 'critRatio', 'ohko', 'damage', 'selfdestruct', 'selfSwitch', 'heal',
  'overrideOffensiveStat', 'overrideDefensiveStat', 'overrideOffensivePokemon', 'ignoreAbility',
  'breaksProtect', 'stallingMove', 'hasCrashDamage', 'mindBlownRecoil', 'struggleRecoil', 'isZ', 'isMax',
  'isNonstandard']));
write('abilities', table(Abilities, ['num', 'name', 'rating', 'flags', 'isNonstandard']));
write('items', table(Items, ['num', 'name', 'gen', 'isBerry', 'isGem', 'naturalGift', 'fling', 'megaStone', 'zMove',
  'onPlate', 'onMemory', 'onDrive', 'forcedForme', 'itemUser', 'isNonstandard']));
write('typechart', table(TypeChart, ['damageTaken', 'isNonstandard']));
write('natures', table(Natures, ['name', 'plus', 'minus']));
write('formats_data', table(FormatsData, ['tier', 'doublesTier', 'natDexTier', 'isNonstandard']));
write('aliases', Aliases);
console.log('pokedex', Object.keys(Pokedex).length, 'moves', Object.keys(Moves).length,
  'abilities', Object.keys(Abilities).length, 'items', Object.keys(Items).length,
  'types', Object.keys(TypeChart).length, 'natures', Object.keys(Natures).length);
