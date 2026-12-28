/** Runs the one-line Python answers that truegain/real/judge.py allows. Nothing here is handed to the browser as code. Every
 *  rule and every price of the judge has its twin here, so that both give the same verdict. tools/range-check.mjs compares them. */
import { quote, Real, real, read, Refused, SPACES, strip, tidy, type Node } from './syntax';

export { Real, Refused, tidy };

const BUDGET = 5_000, LONGEST = 1_000, LARGEST = 1e15, BIG = Number.MAX_SAFE_INTEGER;
/** Steps that the judge does not charge for, over all lists that one program is run on, and how deep calls may nest. */
const WORK = 5e6, DEEP = 900;

/** What a broken answer evaluates to. */
export const NONE = Symbol('no result');
function no(): never { throw NONE; }

export type Value = Fixed | Value[] | Tuple | Range | Dict | Bag | View | Flow | Fn;
type Fixed = null | boolean | number | bigint | string | Real;
type Num = boolean | number | bigint | Real;
type Next = () => Value | undefined; // undefined: there are no more
type Named = Map<string, Value>;
type Key = null | number | bigint | string | object;

export class Tuple { constructor(readonly items: readonly Value[]) {} }
class Range { constructor(readonly start: number, readonly stop: number, readonly step: number, readonly size: number) {} }
class Dict {
  readonly map = new Map<Key, [Value, Value]>();
  set(k: Value, v: Value): void { const key = keyOf(k), old = this.map.get(key); if (old) old[1] = v; else this.map.set(key, [k, v]); }
}
class View { constructor(readonly d: Dict, readonly kind: 'keys' | 'values' | 'items') {} }
/** Anything that can be walked through only once. */
class Flow { constructor(readonly kind: string, readonly next: Next) {} }
/** Anything that can be called. A method remembers what it belongs to. */
class Fn { constructor(readonly name: string, readonly run: (args: Value[], named: Named) => Value, readonly self: Value = null, readonly type = false) {} }

let left = 0, work = 0, deep = 0, vague = false, given: Value[] = [];
function pay(n: number): void { if ((left -= n) < 0) no(); }
function toil(n: number): void { if ((work -= n) < 0) throw new Refused('This answer takes too much work to be checked on this page.'); }

// ------------------------------------------------------------------------------------------------ numbers

const isNum = (v: Value): v is Num => typeof v === 'number' || typeof v === 'boolean' || typeof v === 'bigint' || v instanceof Real;
const whole = (v: boolean | number | bigint): number | bigint => (typeof v === 'boolean' ? Number(v) : v);
const plain = (v: Num): number | bigint => (v instanceof Real ? v.v : whole(v));
const fit = (v: bigint): number | bigint => (v >= -BIG && v <= BIG ? Number(v) : v);
const float = (v: Num): number => { const x = Number(plain(v)); return Number.isFinite(x) || v instanceof Real ? x : no(); };
const long = (v: number): number | bigint => (Number.isFinite(v) ? (Number.isSafeInteger(v) ? v + 0 : BigInt(v)) : no());
/** A whole number for a position or a count. Python takes True as 1 here, but no floats. */
const count = (v: Value | undefined): number => (typeof v === 'number' || typeof v === 'boolean' || typeof v === 'bigint' ? Number(v) : no());
const size = (s: string): number => { let n = s.length; if (/[\ud800-\udfff]/.test(s)) for (const c of s) n -= c.length - 1; return n; };

function math(op: string, x: Value, y: Value): number | bigint | Real {
  if (!isNum(x) || !isNum(y)) return no();
  if (x instanceof Real || y instanceof Real) {
    const a = float(x), b = float(y);
    if (op === '+') return new Real(a + b); if (op === '-') return new Real(a - b); if (op === '*') return new Real(a * b);
    if (b === 0) no(); if (op === '/') return new Real(a / b);
    let rest = a % b, times = (a - rest) / b;
    if (rest !== 0) { if (b < 0 !== rest < 0) { rest += b; times--; } } else rest = b < 0 ? -0 : 0;
    if (op === '%') return new Real(rest);
    const down = Math.floor(times); return new Real(times !== 0 ? (times - down > 0.5 ? down + 1 : down) : a / b < 0 || Object.is(a / b, -0) ? -0 : 0);
  }
  const a = whole(x), b = whole(y);
  if (typeof a === 'number' && typeof b === 'number') {
    if (op === '/') return b === 0 ? no() : new Real(a / b);
    if (op === '%' || op === '//') {
      if (b === 0) no();
      let rest = a % b; if (rest && rest < 0 !== b < 0) rest += b;
      if (op === '%') return rest + 0;
      if (Number.isSafeInteger(a - rest)) return (a - rest) / b + 0;
    } else { const v = op === '+' ? a + b : op === '-' ? a - b : a * b; if (Number.isSafeInteger(v)) return v + 0; }
  }
  toil(200); const p = BigInt(a), q = BigInt(b);
  if (op === '+') return fit(p + q); if (op === '-') return fit(p - q); if (op === '*') return fit(p * q);
  if (q === 0n) no();
  if (op === '/') { // a few more bits than a float holds, the last of which says whether anything was cut off
    const up = p < 0n ? -p : p, by = q < 0n ? -q : q, bits = Math.max(0, by.toString(16).length - up.toString(16).length + 18) * 4;
    const top = up << BigInt(bits), v = Number(top / by | (top % by ? 1n : 0n)) / 2 ** (bits >> 1) / 2 ** (bits - (bits >> 1));
    return Number.isFinite(v) ? new Real(p < 0n !== q < 0n ? -v : v) : no();
  }
  let rest = p % q; if (rest && rest < 0n !== q < 0n) rest += q;
  return fit(op === '%' ? rest : (p - rest) / q);
}

/** Digits of any script as 0 to 9: they come in runs of ten, so a digit is worth its place in the run. */
export function digits(s: string): string {
  return s.replace(/[^\x00-\x7f]/gu, (c) => { if (!/\p{Nd}/u.test(c)) return c; let n = 0; while (/\p{Nd}/u.test(String.fromCodePoint(c.codePointAt(0)! - n - 1))) n++; return String(n % 10); });
}

function toInt(s: string, base: number): number | bigint {
  let t = digits(strip(s)).toLowerCase(), v = 0n; const minus = t[0] === '-'; if (/^[+-]/.test(t)) t = t.slice(1);
  const own = { '0x': 16, '0o': 8, '0b': 2 }[t.slice(0, 2)];
  if (own && (base === 0 || base === own)) { base = own; t = t.slice(2).replace(/^_/, ''); } else if (base === 0) { base = 10; if (/^0[0_]*[1-9]/.test(t)) no(); }
  if (!/^[\da-z]+(?:_[\da-z]+)*$/.test(t)) no();
  t = t.replaceAll('_', ''); if (t.length > 4300 && ![2, 4, 8, 16, 32].includes(base)) no(); toil(t.length);
  for (const c of t) { const d = parseInt(c, 36); if (d >= base) no(); v = v * BigInt(base) + BigInt(d); }
  return fit(minus ? -v : v);
}

function toFloat(s: string): Real {
  const t = digits(strip(s)).toLowerCase(), odd = /^([+-]?)(inf|infinity|nan)$/.exec(t);
  if (odd) return new Real(odd[2] === 'nan' ? NaN : odd[1] === '-' ? -Infinity : Infinity);
  const n = '\\d+(?:_\\d+)*'; if (!new RegExp(`^[+-]?(?:${n}\\.?(?:${n})?|\\.${n})(?:e[+-]?${n})?$`).test(t)) no();
  return new Real(Number(t.replaceAll('_', '')));
}

function round(v: Value, to: Value): Value {
  if (!isNum(v)) return no();
  const half = (up: bigint, down: bigint): bigint => { // to the nearest, and to the even one of two that are as near
    const sign = up < 0n ? -1n : 1n, a = up * sign, q = a / down, twice = (a - q * down) * 2n; return sign * (twice > down || (twice === down && q % 2n) ? q + 1n : q);
  };
  if (!(v instanceof Real)) { const n = to === null ? 0 : count(to); if (n >= 0) return whole(v); if (n < -5000) return 0; toil(200); const ten = 10n ** BigInt(-n); return fit(half(BigInt(whole(v)), ten) * ten); }
  const x = v.v, n = to === null ? 0 : count(to);
  if (!Number.isFinite(x)) return to === null ? no() : v;
  if (to !== null && (n > 323 || x === 0)) return new Real(x); if (n < -308) return new Real(0 * x);
  let up = x, twos = 0; while (!Number.isInteger(up)) { up *= 2; twos++; }
  const top = BigInt(up) * 10n ** BigInt(Math.max(0, n)), q = half(top, (1n << BigInt(twos)) * 10n ** BigInt(Math.max(0, -n)));
  if (to === null) return fit(q);
  const r = Number(`${q}e${-n}`); return Number.isFinite(r) ? new Real(r === 0 && x < 0 ? -0 : r) : no();
}

// ------------------------------------------------------------------------------------------------ equal, smaller, inside

const isSet = (v: Value): v is Bag | View => v instanceof Bag || (v instanceof View && v.kind !== 'values');
const many = (v: Bag | View): number => (v instanceof Bag ? v.used : v.d.map.size);
const within = (a: Bag | View, b: Bag | View): boolean => (a instanceof Bag ? a.entries().map((e) => e.v) : list(a)).every((x) => holds(b, x));

/** `a == b` */
function equal(a: Value, b: Value): boolean {
  if (a instanceof Real && b instanceof Real) return a.v === b.v; // which is false for nan, even for the very same one
  if (a === b) return true;
  if (isNum(a) && isNum(b)) return plain(a) == plain(b);
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return false;
  if (Array.isArray(a)) return Array.isArray(b) && alike(a, b);
  if (a instanceof Tuple) return b instanceof Tuple && alike(a.items, b.items);
  if (a instanceof Range) return b instanceof Range && a.size === b.size && (a.size === 0 || (a.start === b.start && (a.size === 1 || a.step === b.step)));
  if (a instanceof Dict) return b instanceof Dict && a.map.size === b.map.size && [...a.map].every(([k, [, v]]) => { toil(1); const other = b.map.get(k); return other !== undefined && same(v, other[1]); });
  if (isSet(a)) return isSet(b) && many(a) === many(b) && within(a, b);
  return a instanceof Fn && b instanceof Fn && a.self !== null && a.self === b.self && a.name === b.name;
}
/** How Python compares things inside of a list: the very same thing is always equal to itself. */
const same = (a: Value, b: Value): boolean => a === b || equal(a, b);
const alike = (a: readonly Value[], b: readonly Value[]): boolean => { toil(1); return a.length === b.length && a.every((x, i) => { toil(1); return same(x, b[i]!); }); };

const fits = (op: string, c: number): boolean => (op === '<' ? c < 0 : op === '<=' ? c <= 0 : op === '>' ? c > 0 : c >= 0);
function before(a: string, b: string): number {
  if (a === b) return 0; toil(Math.min(a.length, b.length));
  if (!/[\ud800-\udfff]/.test(a + b)) return a < b ? -1 : 1;
  const x = [...a], y = [...b], i = x.findIndex((c, k) => c !== y[k]); return i < 0 ? -1 : y[i] === undefined || x[i]!.codePointAt(0)! > y[i]!.codePointAt(0)! ? 1 : -1;
}

/** `a < b` and its three relatives */
function order(op: string, a: Value, b: Value): boolean {
  if (isNum(a) && isNum(b)) { const x = plain(a), y = plain(b); if (x !== x || y !== y) vague = true; return op === '<' ? x < y : op === '<=' ? x <= y : op === '>' ? x > y : x >= y; }
  if (typeof a === 'string' && typeof b === 'string') return fits(op, before(a, b));
  const [x, y] = Array.isArray(a) && Array.isArray(b) ? [a, b] : a instanceof Tuple && b instanceof Tuple ? [a.items, b.items] : [];
  if (x && y) { for (let i = 0; i < x.length && i < y.length; i++) { toil(1); if (!same(x[i]!, y[i]!)) return order(op, x[i]!, y[i]!); } return fits(op, x.length - y.length); }
  if (!isSet(a) || !isSet(b)) return no();
  vague = true; const [small, large] = op[0] === '<' ? [a, b] : [b, a];
  return (op.length > 1 ? many(small) <= many(large) : many(small) < many(large)) && within(small, large);
}

/** `x in box` */
function holds(box: Value, x: Value): boolean {
  if (typeof box === 'string') return typeof x === 'string' ? box.includes(x) : no();
  if (box instanceof Dict) return box.map.has(keyOf(x));
  if (box instanceof Bag) return !(x instanceof Bag) && box.seek(entry(x)) >= 0;
  if (box instanceof View && box.kind === 'keys') return box.d.map.has(keyOf(x));
  if (box instanceof View && box.kind === 'items') { if (!(x instanceof Tuple) || x.items.length !== 2) return false; const got = box.d.map.get(keyOf(x.items[0]!)); return got !== undefined && same(got[1], x.items[1]!); }
  const next = iterate(box); for (let v; (v = next()) !== undefined;) { toil(1); if (same(v, x)) return true; }
  return false;
}

/** `a is b`. Python may or may not keep one copy of equal numbers and texts, so the page does not guess. */
function is(a: Value, b: Value): boolean {
  if (typeof a === 'number' && typeof b === 'number' && a === b && a >= -5 && a <= 256) return true;
  if (a !== null && typeof a !== 'boolean' && typeof a === typeof b && (typeof a !== 'object' || (a !== b && (a instanceof Real || a instanceof Tuple))) && equal(a, b)) throw new Refused('Whether “is” holds for two equal values depends on the Python version.');
  return a === b;
}

// ------------------------------------------------------------------------------------------------ dicts and sets

const NUMBERS = new WeakMap<object, number>(); let last = 0;
function keyOf(v: Value): Key {
  if (typeof v === 'number' || typeof v === 'bigint' || v === null) return v;
  if (typeof v === 'boolean') return Number(v);
  if (typeof v === 'string') return `"${v}`;
  if (v instanceof Real) return Number.isNaN(v.v) ? v : Number.isInteger(v.v) ? long(v.v) : v.v;
  if (v instanceof Range) return `r${v.size},${v.size ? v.start : ''},${v.size > 1 ? v.step : ''}`;
  if (v instanceof Tuple) {
    toil(v.items.length);
    return `(${v.items.map((x) => { const k = keyOf(x); if (typeof k === 'string') return k.length + k; if (typeof k !== 'object' || k === null) return String(k); if (!NUMBERS.has(k)) NUMBERS.set(k, ++last); return `#${NUMBERS.get(k)!}`; }).join()}`;
  }
  return Array.isArray(v) || v instanceof Dict || isSet(v) ? no() : v;
}

const U = 64, PRIME = 2n ** 61n - 1n, cut = (v: bigint): bigint => BigInt.asUintN(U, v), turn = (v: bigint, n: bigint): bigint => cut(v << n) | (v >> (64n - n));
/** Python's hash of a text, for the seed 0. Python picks another seed for every run, so there is no one order to copy. */
function hashText(s: string): bigint {
  if (!s) return 0n;
  const points = Array.from(s, (c) => c.codePointAt(0)!), top = points.reduce((a, b) => Math.max(a, b), 0), wide = top < 256 ? 1 : top < 65536 ? 2 : 4;
  const bytes = points.flatMap((c) => Array.from({ length: wide }, (_, i) => (c >>> (8 * i)) & 255)); toil(bytes.length);
  let a = 0x736f6d6570736575n, b = 0x646f72616e646f6dn, c = 0x6c7967656e657261n, d = 0x7465646279746573n;
  const mix = (): void => { a = cut(a + b); c = cut(c + d); b = turn(b, 13n) ^ a; d = turn(d, 16n) ^ c; a = turn(a, 32n); c = cut(c + b); a = cut(a + d); b = turn(b, 17n) ^ c; d = turn(d, 21n) ^ a; c = turn(c, 32n); };
  for (let i = 0; i <= bytes.length; i += 8) {
    let word = i + 8 > bytes.length ? BigInt(bytes.length & 255) << 56n : 0n; for (let k = 0; k < 8 && i + k < bytes.length; k++) word |= BigInt(bytes[i + k]!) << BigInt(8 * k);
    d ^= word; mix(); a ^= word;
  }
  c ^= 255n; mix(); mix(); mix(); return a ^ b ^ c ^ d;
}
function hash(v: Value): bigint {
  if (typeof v === 'string') return hashText(v);
  if (v instanceof Tuple) {
    const one = 11400714785074694791n, two = 14029467366897019727n, five = 2870177450012600261n; let h = five;
    for (const x of v.items) h = cut(turn(cut(h + cut(hash(x)) * two), 31n) * one);
    return cut(h + (BigInt(v.items.length) ^ five ^ 3527539n));
  }
  if (!isNum(v)) return 7919n; // see `loose`
  let x = plain(v), twos = 0;
  if (typeof x === 'number') { if (!Number.isFinite(x)) return x > 0 ? 314159n : x < 0 ? -314159n : 7919n; while (!Number.isInteger(x)) { x *= 2; twos++; } }
  const n = BigInt(x), h = (((n < 0n ? -n : n) % PRIME) << BigInt((61 - (twos % 61)) % 61)) % PRIME; return n >= 0n ? h : h === 1n ? -2n : -h;
}

/** Whether Python hashes a value by its place in memory. */
const loose = (v: Value): boolean => v === null || (v instanceof Real ? v.v !== v.v : v instanceof Tuple ? v.items.some(loose) : v instanceof Fn || v instanceof Flow || v instanceof View);
interface Entry { v: Value; k: Key; h: number | bigint }
const entry = (v: Value): Entry => { const k = keyOf(v); if (typeof k === 'number' && k >= 0 && k < 2 ** 50 && Number.isInteger(k)) return { v, k, h: k }; const h = hash(v); return { v, k, h: cut(h === -1n ? -2n : h) }; };

/** A set that keeps its items in the same places as CPython does, since the order of a set can decide a verdict. */
class Bag {
  used = 0; private fill = 0; private mask = 7; private table: (Entry | null | undefined)[] = []; // null: something was removed here
  /** The place of an entry, or ~place of the first free one. */
  seek({ k, h }: Entry): number {
    const { mask, table } = this; let far = h, i = typeof h === 'number' ? h % (mask + 1) : Number(h & BigInt(mask));
    for (;;) {
      for (let at = i, end = i + 9 <= mask ? i + 9 : i; at <= end; at++) { const e = table[at]; if (e === undefined) return ~at; if (e && e.k === k) return at; }
      if (typeof far === 'number') { far = Math.floor(far / 32); i = (i * 5 + 1 + far) % (mask + 1); } else { far >>= 5n; i = Number((BigInt(i * 5 + 1) + far) & BigInt(mask)); }
    }
  }
  private put(e: Entry): void { const at = this.seek(e); if (at < 0) { this.table[~at] = e; this.fill++; this.used++; } }
  private grow(least: number): void { const old = this.entries(); this.mask = 7; while (this.mask < least) this.mask = this.mask * 2 + 1; this.table = []; this.fill = this.used = 0; for (const e of old) this.put(e); }
  private room(n: number): void { if ((this.fill + n) * 5 >= this.mask * 3) this.grow((this.used + n) * 2); }
  entries(): Entry[] { const out: Entry[] = []; if (this.used) for (let i = 0; i <= this.mask; i++) { const e = this.table[i]; if (e) out.push(e); } return out; }
  add(e: Entry): void { const n = this.fill; this.put(e); if (this.fill > n && this.fill * 5 >= this.mask * 3) this.grow(this.used * 4); }
  update(other: Value): this {
    if (other instanceof Bag) {
      if (other === this || !other.used) return this;
      this.room(other.used);
      if (!this.fill && this.mask === other.mask && other.fill === other.used) { this.table = other.table.slice(); this.fill = this.used = other.used; }
      else if (!this.fill) for (const e of other.entries()) this.put(e);
      else for (const e of other.entries()) this.add(e);
    } else { if (other instanceof Dict) this.room(other.map.size); for (const v of list(other)) this.add(entry(v)); }
    return this;
  }
  minus(other: Value): this {
    for (const e of other instanceof Bag ? other.entries() : list(other).map(entry)) { const at = this.seek(e); if (at >= 0) { this.table[at] = null; this.used--; } }
    if (this.fill - this.used > Math.floor(this.mask / 4)) this.grow(this.used * 4);
    return this;
  }
}
const bag = (from: Value): Bag => new Bag().update(from);
function meet(a: Bag, b: Value): Bag {
  if (a === b) return bag(a);
  const out = new Bag();
  if (b instanceof Bag) { const [small, large] = b.used > a.used ? [a, b] : [b, a]; for (const e of small.entries()) if (large.seek(e) >= 0) out.add(e); return out; }
  const next = iterate(b); for (let v; (v = next()) !== undefined;) { toil(1); const e = entry(v); if (a.seek(e) < 0) continue; out.add(e); if (out.used === a.used) break; }
  return out;
}
function minus(a: Value, b: Value): Value {
  if (isNum(a) && isNum(b)) return math('-', a, b);
  if (a instanceof Bag && b instanceof Bag) { if (a.used >> 2 > b.used) return bag(a).minus(b); const out = new Bag(); for (const e of a.entries()) if (b.seek(e) < 0) out.add(e); return out; }
  return (a instanceof View && a.kind !== 'values') || (b instanceof View && b.kind !== 'values') ? bag(a instanceof View && a.kind === 'keys' ? a.d : a).minus(b) : no();
}

// ------------------------------------------------------------------------------------------------ walking through things

function iterate(v: Value): Next {
  let i = 0;
  if (Array.isArray(v)) { let a = v; return () => (i < a.length ? a[i++] : ((a = []), undefined)); }
  if (v instanceof Tuple) return () => v.items[i++];
  if (typeof v === 'string') { const all = [...v]; return () => all[i++]; }
  if (v instanceof Range) return () => (i < v.size ? v.start + v.step * i++ : undefined);
  if (v instanceof Bag) {
    const all = v.entries(); if (all.length > 1 && all.some((e) => loose(e.v))) throw new Refused('Python has no fixed order for a set with None or a function in it.');
    return () => all[i++]?.v;
  }
  if (v instanceof Flow) return v.next;
  if (!(v instanceof Dict || v instanceof View)) return no();
  const map = v instanceof Dict ? v.map : v.d.map, kind = v instanceof Dict ? 'keys' : v.kind, n = map.size, all = map.values();
  return () => { if (map.size !== n) no(); const r = all.next(); if (r.done) return undefined; const [k, x] = r.value; return kind === 'keys' ? k : kind === 'values' ? x : new Tuple([k, x]); };
}
function list(v: Value): Value[] {
  if (Array.isArray(v)) { toil(v.length); return v.slice(); }
  const next = iterate(v), out: Value[] = []; for (let x; (x = next()) !== undefined;) { toil(1); out.push(x); } return out;
}
const flow = (kind: string, next: Next): Flow => new Flow(kind, next);
const truth = (v: Value): boolean => {
  if (typeof v !== 'object') return Boolean(v);
  if (v === null) return false;
  if (v instanceof Real) return v.v !== 0;
  return v instanceof Flow || v instanceof Fn || length(v) > 0;
};
function length(v: Value): number {
  if (typeof v === 'string') return size(v);
  if (Array.isArray(v)) return v.length;
  if (v instanceof Tuple) return v.items.length;
  if (v instanceof Range) return v.size;
  return v instanceof Bag ? v.used : v instanceof Dict ? v.map.size : v instanceof View ? v.d.map.size : no();
}

/** Charges for everything inside a value and hands it on. */
function look(v: Value): Value {
  if (typeof v === 'number') { pay(1); return v; }
  const waiting: Value[] = [v];
  while (waiting.length) {
    const x = waiting.pop()!; pay(typeof x === 'string' ? 1 + size(x) : 1);
    if (x === null || typeof x !== 'object') continue;
    const inside = Array.isArray(x) ? x : x instanceof Tuple ? x.items : x instanceof Bag ? x.entries().map((e) => e.v) : x instanceof Dict ? [...x.map.values()].flat() : null;
    if (!inside) continue;
    if (inside.length > left) no();
    for (const y of inside) if (typeof y === 'number') left--; else waiting.push(y);
    pay(0);
  }
  return v;
}

// ------------------------------------------------------------------------------------------------ positions and slices

/** Python's slice.indices: where to start, where to stop, the step, and how many that is. */
function span(n: number, [from, to, by]: readonly Value[]): [number, number, number, number] {
  const step = by === null ? 1 : count(by); if (step === 0) no();
  const low = step < 0 ? -1 : 0, high = step < 0 ? n - 1 : n, place = (v: Value, other: number): number => { if (v === null) return other; const x = count(v); return x < 0 ? Math.max(low, x + n) : Math.min(high, x); };
  const start = place(from!, step < 0 ? high : low), stop = place(to!, step < 0 ? low : high);
  return [start, stop, step, Math.max(0, step > 0 ? Math.ceil((stop - start) / step) : Math.ceil((start - stop) / -step))];
}
const spot = (v: Value, n: number): number => { const x = count(v), i = x < 0 ? x + n : x; return i >= 0 && i < n ? i : no(); };

function part(v: Value, at: readonly Value[]): Value {
  if (v instanceof Range) { const [a, b, s, n] = span(v.size, at); return new Range(v.start + a * v.step, v.start + b * v.step, v.step * s, n); }
  const all = Array.isArray(v) ? v : v instanceof Tuple ? v.items : typeof v === 'string' ? [...v] : no(), [start, , step, n] = span(all.length, at);
  toil(n); const out = step === 1 ? all.slice(start, start + n) : Array.from({ length: n }, (_, i) => all[start + i * step]!);
  return typeof v === 'string' ? out.join('') : v instanceof Tuple ? new Tuple(out) : (out as Value[]);
}
function item(v: Value, at: Value): Value {
  if (Array.isArray(v)) return v[typeof at === 'number' && at >= 0 && at < v.length ? at : spot(at, v.length)]!;
  if (v instanceof Dict) return (v.map.get(keyOf(at)) ?? no())[1];
  if (v instanceof Tuple) return v.items[spot(at, v.items.length)]!;
  if (typeof v === 'string') { const all = /[\ud800-\udfff]/.test(v) ? [...v] : v; return all[spot(at, all.length)]!; }
  if (v instanceof Range) return v.start + v.step * spot(at, v.size);
  if (v instanceof Fn && v.type && ['list', 'dict', 'set', 'tuple', 'enumerate'].includes(v.name)) return new Fn(v.name, v.run, null, true); // list[int] works like list
  return no();
}
function store(v: Value, at: Value | Value[], sliced: boolean, x: Value): void {
  if (v instanceof Dict && !sliced) { v.set(at as Value, x); return; }
  if (!Array.isArray(v)) no();
  const all = v as Value[]; if (!sliced) { all[spot(at as Value, all.length)] = x; return; }
  const [start, stop, step, n] = span(all.length, at as Value[]), items = list(x);
  if (step === 1) all.splice(start, Math.max(0, stop - start), ...items);
  else { if (items.length !== n) no(); items.forEach((y, i) => { all[start + i * step] = y; }); }
}

// ------------------------------------------------------------------------------------------------ writing values

const ending = (v: number | bigint): string => { const s = String(v); return s.replace('-', '').length > 4300 ? no() : s; };
/** Python's repr. */
export function repr(v: Value): string {
  const all = (items: readonly Value[]): string => { toil(items.length); return items.map(repr).join(', '); };
  if (v === null) return 'None';
  if (typeof v === 'boolean') return v ? 'True' : 'False';
  if (typeof v === 'number' || typeof v === 'bigint') return ending(v);
  if (typeof v === 'string') { toil(v.length); return quote(Array.from(v, (c) => c.codePointAt(0)!)); }
  if (v instanceof Real) return real(v.v);
  if (Array.isArray(v)) return `[${all(v)}]`;
  if (v instanceof Tuple) return `(${all(v.items)}${v.items.length === 1 ? ',' : ''})`;
  if (v instanceof Bag) return v.used ? `{${all(list(v))}}` : 'set()';
  if (v instanceof Dict) return `{${[...v.map.values()].map(([k, x]) => `${repr(k)}: ${repr(x)}`).join(', ')}}`;
  if (v instanceof Range) return `range(${v.start}, ${v.stop}${v.step === 1 ? '' : `, ${v.step}`})`;
  if (v instanceof View) return `dict_${v.kind}([${all(list(v))}])`;
  if (v instanceof Fn && v.type && FUNCTIONS.get(v.name) === v) return `<class '${v.name}'>`;
  throw new Refused('Python writes this value with a place in memory, which is never the same twice.');
}
const text = (v: Value): string => (typeof v === 'string' ? v : repr(v));

// ------------------------------------------------------------------------------------------------ functions

const NOTHING: Named = new Map();
/** Calls a function without charging, as sorted, map and filter do. */
const raw = (f: Value, ...args: Value[]): Value => { toil(1); return f instanceof Fn ? f.run(args, NOTHING) : no(); };
/** Puts arguments given by name behind those given by place. */
function bind(args: Value[], named: Named, least: number, most: number, names: string[] = []): (Value | undefined)[] {
  const out: (Value | undefined)[] = args.slice(); if (args.length > most) no();
  for (const [k, v] of named) { const i = most - names.length + names.indexOf(k); if (!names.includes(k) || out[i] !== undefined) no(); out[i] = v; }
  for (let i = 0; i < least; i++) if (out[i] === undefined) no();
  return out;
}
/** Only the named arguments in `names` are allowed. */
const only = (named: Named, ...names: string[]): Value[] => { for (const k of named.keys()) if (!names.includes(k)) no(); return names.map((k) => named.get(k) ?? null); };

function best(op: '<' | '>', args: Value[], named: Named): Value {
  const [key] = only(named, 'key', 'default'), other = named.get('default'); if (!args.length || (args.length > 1 && other !== undefined)) no();
  const next = iterate(args.length > 1 ? args : args[0]!); let top: Value | undefined, most: Value = null;
  for (let v; (v = next()) !== undefined;) { toil(1); const by = key === null ? v : raw(key!, v); if (top === undefined || order(op, by, most)) { top = v; most = by; } }
  return top !== undefined ? top : other !== undefined ? other : no();
}
function sorted(args: Value[], named: Named): Value {
  const [key, back] = only(named, 'key', 'reverse'), items = list(bind(args, NOTHING, 1, 1)[0]!), down = named.has('reverse') && count(back) !== 0;
  const keys = key === null ? items : items.map((v) => raw(key!, v)); toil(items.length * 10);
  if (keys.every((k) => typeof k === 'number')) return items.map((_, i) => i).sort((i, j) => (down ? -1 : 1) * ((keys[i] as number) - (keys[j] as number))).map((i) => items[i]!);
  vague = false; const out = items.map((_, i) => i).sort((i, j) => { const [a, b] = down ? [keys[j]!, keys[i]!] : [keys[i]!, keys[j]!]; return order('<', a, b) ? -1 : order('<', b, a) ? 1 : 0; });
  if (vague && items.length > 2) throw new Refused('Sets and “nan” have no clear order to sort by.');
  return out.map((i) => items[i]!);
}
function sum(args: Value[], named: Named): Value {
  const [from, start = 0] = bind(args, named, 1, 2, ['start']); if (typeof start === 'string') no();
  const next = iterate(from!); let all: Value = start; for (let v; (v = next()) !== undefined;) { toil(1); all = plus(all, v); } return all;
}
function plus(a: Value, b: Value): Value {
  if (typeof a === 'string' && typeof b === 'string') { toil(a.length + b.length); return a + b; }
  if (Array.isArray(a) && Array.isArray(b)) { toil(a.length + b.length); return [...a, ...b]; }
  if (a instanceof Tuple && b instanceof Tuple) { toil(a.items.length + b.items.length); return b.items.length ? (a.items.length ? new Tuple([...a.items, ...b.items]) : b) : a; }
  return math('+', a, b);
}
function times(a: Value, b: Value): Value {
  if (isNum(a) && isNum(b)) return math('*', a, b);
  const [v, by] = isNum(b) ? [a, b] : [b, a], all = typeof v === 'string' ? v : Array.isArray(v) ? v : v instanceof Tuple ? v.items : no(), n = Math.max(0, count(by));
  if (length(v) * n > LONGEST) no(); if (n > BIG) no(); toil(all.length * n);
  if (typeof all === 'string') return all.length ? all.repeat(n) : '';
  if (v instanceof Tuple && n === 1) return v;
  const out: Value[] = []; if (all.length) for (let i = 0; i < n; i++) out.push(...all); return v instanceof Tuple ? new Tuple(out) : out;
}
/** `-v` */
const negative = (v: Value): Value => (v instanceof Real ? new Real(-v.v) : math('-', 0, v));
const positive = (v: Value): Value => (v instanceof Real ? v : isNum(v) ? whole(v) : no());
const small = (v: Value): Value => (isNum(v) && (plain(v) > LARGEST || plain(v) < -LARGEST) ? no() : v);

function range(args: Value[], named: Named): Value {
  if (named.size || !args.length || args.length > 3) no();
  const all = args.map(count), [start, stop, step] = all.length === 1 ? [0, all[0]!, 1] : [all[0]!, all[1]!, all[2] ?? 1]; if (step === 0) no();
  const n = Math.max(0, Math.ceil((stop - start) / step)); if (n > 50) no();
  if ([start, stop, step].some((v) => Math.abs(v) > 2 ** 50)) throw new Refused('These numbers are too large for this page.');
  return new Range(start, stop, step, n);
}

const type = (name: string, run: (args: Value[], named: Named) => Value): [string, Fn] => [name, new Fn(name, run, null, true)];
const plainly = (name: string, run: (v: Value) => Value): [string, Fn] => [name, new Fn(name, (args, named) => run(bind(args, named, 1, 1)[0]!))];
const maybe = (name: string, empty: () => Value, run: (v: Value) => Value): [string, Fn] => type(name, (args, named) => { const [v] = bind(args, named, 0, 1); return v === undefined ? empty() : run(v); });

const FUNCTIONS = new Map<string, Fn>([
  plainly('abs', (v) => (v instanceof Real ? new Real(Math.abs(v.v)) : isNum(v) ? (plain(v) < 0 ? math('-', 0, v) : whole(v)) : no())),
  plainly('all', (v) => { const next = iterate(v); for (let x; (x = next()) !== undefined;) { toil(1); if (!truth(x)) return false; } return true; }),
  plainly('any', (v) => { const next = iterate(v); for (let x; (x = next()) !== undefined;) { toil(1); if (truth(x)) return true; } return false; }),
  maybe('bool', () => false, truth),
  type('dict', (args, named) => {
    const out = new Dict(), [from] = bind(args, NOTHING, 0, 1);
    if (from instanceof Dict) for (const [k, v] of from.map.values()) out.set(k, v);
    else if (from !== undefined) for (const pair of list(from)) { const two = list(pair); if (two.length !== 2) no(); out.set(two[0]!, two[1]!); }
    for (const [k, v] of named) out.set(k, v);
    return out;
  }),
  type('enumerate', (args, named) => { const [from, start = 0] = bind(args, named, 1, 2, ['iterable', 'start']); count(start); const next = iterate(from!); let i: Value = whole(start as number); return flow('enumerate', () => { const v = next(); if (v === undefined) return v; const pair = new Tuple([i, v]); i = math('+', i, 1); return pair; }); }),
  type('filter', (args, named) => { const [f, from] = bind(args, named, 2, 2) as [Value, Value], next = iterate(from); return flow('filter', () => { for (let v; (v = next()) !== undefined;) { toil(1); if (truth(f === null ? v : raw(f, v))) return v; } return undefined; }); }),
  maybe('float', () => new Real(0), (v) => (v instanceof Real ? v : isNum(v) ? new Real(float(v)) : typeof v === 'string' ? toFloat(v) : no())),
  type('int', (args, named) => {
    const [v, base] = bind(args, named, named.size ? 1 : 0, 2, ['base']); if (v === undefined) return 0;
    if (base !== undefined) { const b = count(base); return typeof v === 'string' && (b === 0 || (b > 1 && b < 37)) ? toInt(v, b) : no(); }
    return v instanceof Real ? long(Math.trunc(v.v)) : isNum(v) ? whole(v) : typeof v === 'string' ? toInt(v, 10) : no();
  }),
  plainly('len', length),
  maybe('list', () => [], list),
  type('map', (args, named) => { const [f, ...from] = args; if (!from.length || named.size) no(); const all = from.map(iterate); return flow('map', () => { const got: Value[] = []; for (const next of all) { const v = next(); if (v === undefined) return v; got.push(v); } return raw(f!, ...got); }); }),
  ['max', new Fn('max', (args, named) => best('>', args, named))],
  ['min', new Fn('min', (args, named) => best('<', args, named))],
  type('reversed', (args, named) => {
    const v = bind(args, named, 1, 1)[0]!, all = Array.isArray(v) ? v : v instanceof Tuple || typeof v === 'string' || v instanceof Range || v instanceof Dict || v instanceof View ? list(v) : no();
    let i = all.length; const dict = v instanceof Dict ? v : v instanceof View ? v.d : null;
    return flow(typeof v === 'string' || v instanceof Tuple ? 'reversed' : 'backwards', () => { if (dict && dict.map.size !== all.length) no(); if (i > all.length) i = 0; return i > 0 ? all[--i] : undefined; });
  }),
  ['round', new Fn('round', (args, named) => { const [v, to = null] = bind(args, named, 1, 2, ['number', 'ndigits']); return round(v!, to); })],
  maybe('set', () => new Bag(), bag),
  ['sorted', new Fn('sorted', sorted)],
  type('str', (args, named) => { const [v, a, b] = bind(args, named, 0, 3, ['object', 'encoding', 'errors']); return a !== undefined || b !== undefined ? no() : v === undefined ? '' : text(v); }),
  ['sum', new Fn('sum', sum)],
  maybe('tuple', () => new Tuple([]), (v) => (v instanceof Tuple ? v : new Tuple(list(v)))),
  type('zip', (args, named) => {
    const strict = truth(only(named, 'strict')[0]!), all = args.map(iterate);
    return flow('zip', () => {
      const got: Value[] = []; if (!all.length) return undefined;
      for (const [i, next] of all.entries()) { const v = next(); if (v !== undefined) { got.push(v); continue; } if (strict && (i > 0 || all.slice(1).some((n) => n() !== undefined))) no(); return undefined; }
      return new Tuple(got);
    });
  }),
  ['range', new Fn('range', range)],
]);

type Method = (self: never, args: Value[], named: Named) => Value;
const counted: Method = (self: Value, args, named) => { const [x] = bind(args, named, 1, 1); let n = 0; for (const v of list(self)) if (same(v, x!)) n++; return n; };
const placed: Method = (self: Value, args, named) => {
  const all = list(self), [x, from = 0, to = all.length] = bind(args, named, 1, self instanceof Range ? 1 : 3), clip = (v: Value): number => { const i = count(v); return i < 0 ? Math.max(0, i + all.length) : i; };
  for (let i = clip(from), end = Math.min(all.length, clip(to)); i < end; i++) if (same(all[i]!, x!)) return i;
  return no();
};
/** The part of a text that count and index look at, and where it starts. */
function piece(self: string, args: Value[], named: Named): [string, string, number] | null {
  const [x, from = null, to = null] = bind(args, named, 1, 3); if (typeof x !== 'string') no();
  const all = [...self], n = all.length, clip = (v: Value, other: number): number => { if (v === null) return other; const i = count(v); return i < 0 ? Math.max(0, i + n) : i; }, start = clip(from, 0), end = Math.min(n, clip(to, n)); toil(n);
  return start > end ? null : [all.slice(start, end).join(''), x as string, start];
}
const DIGIT = /^[\p{Nd}\xb2\xb3\xb9\u1369-\u1371\u19da\u2070\u2074-\u2079\u2080-\u2089\u2460-\u2468\u2474-\u247c\u2488-\u2490\u24ea\u24f5-\u24fd\u24ff\u2776-\u277e\u2780-\u2788\u278a-\u2792\u{10a40}-\u{10a43}\u{10e60}-\u{10e68}\u{11052}-\u{1105a}\u{1f100}-\u{1f10a}]+$/u;
const GAP = new RegExp(`^[${SPACES}]+`), GAPS = new RegExp(`[${SPACES}]`);
const METHODS: Record<string, Record<string, Method>> = {
  list: { count: counted, index: placed }, tuple: { count: counted, index: placed }, range: { count: counted, index: placed },
  str: {
    count: (self: string, args, named) => { const p = piece(self, args, named); return p === null ? 0 : p[1] ? p[0].split(p[1]).length - 1 : size(p[0]) + 1; },
    index: (self: string, args, named) => { const p = piece(self, args, named) ?? no(), i = p[0].indexOf(p[1]); return i < 0 ? no() : p[2] + size(p[0].slice(0, i)); },
    isdigit: (self: string, args, named) => { bind(args, named, 0, 0); return DIGIT.test(self); },
    join: (self: string, args, named) => { const all = list(bind(args, named, 1, 1)[0]!); if (!all.every((v) => typeof v === 'string')) no(); toil(all.reduce<number>((n, v) => n + (v as string).length + self.length, 0)); return all.join(self); },
    split: (self: string, args, named) => {
      const [by = null, most = -1] = bind(args, named, 0, 2, ['sep', 'maxsplit']), max = count(most), out: string[] = []; toil(self.length);
      if (by !== null && (typeof by !== 'string' || !by)) no();
      let rest = by === null ? self.replace(GAP, '') : self;
      while (rest || by !== null) {
        const at = out.length === max ? -1 : by === null ? rest.search(GAPS) : rest.indexOf(by as string); toil(1);
        if (at < 0) { out.push(rest); break; }
        out.push(rest.slice(0, at)); rest = by === null ? rest.slice(at).replace(GAP, '') : rest.slice(at + (by as string).length);
      }
      return out;
    },
  },
  dict: {
    fromkeys: (_: Value, args, named) => { const [from, v = null] = bind(args, named, 1, 2), out = new Dict(); for (const k of list(from!)) out.set(k, v); return out; },
    get: (self: Dict, args, named) => { const [k, other = null] = bind(args, named, 1, 2), got = self.map.get(keyOf(k!)); return got ? got[1] : other; },
    items: (self: Dict, args, named) => { bind(args, named, 0, 0); return new View(self, 'items'); },
    keys: (self: Dict, args, named) => { bind(args, named, 0, 0); return new View(self, 'keys'); },
    values: (self: Dict, args, named) => { bind(args, named, 0, 0); return new View(self, 'values'); },
  },
  set: {
    union: (self: Bag, args, named) => { if (named.size) no(); const out = bag(self); for (const x of args) if (x !== self) out.update(x); return out; },
    intersection: (self: Bag, args, named) => { if (named.size) no(); return args.length ? args.reduce<Bag>((a, b) => meet(a, b), self) : bag(self); },
  },
};
const ALLOWED = new Set(Object.values(METHODS).flatMap(Object.keys));
const kind = (v: Value): string => (Array.isArray(v) ? 'list' : v instanceof Tuple ? 'tuple' : typeof v === 'string' ? 'str' : v instanceof Dict ? 'dict' : v instanceof Bag ? 'set' : v instanceof Range ? 'range' : '');

function dot(v: Value, name: string): Fn {
  const m = METHODS[v instanceof Fn ? (v.type ? v.name : '') : kind(v)]?.[name] as ((self: Value, args: Value[], named: Named) => Value) | undefined; if (!m) return no();
  if (name === 'fromkeys') return new Fn(name, (args, named) => m(null, args, named));
  if (v instanceof Fn) return new Fn(name, (args, named) => (args.length && kind(args[0]!) === v.name ? m(args[0]!, args.slice(1), named) : no()));
  return new Fn(name, (args, named) => m(v, args, named), v);
}

/** A call written in the answer: charged for everything it touches, as in the judge. */
function call(f: Value, args: Value[], named: Named): Value {
  pay(3); look(f instanceof Fn ? f.self : null); for (const v of args) look(v);
  for (const [k, v] of named) { pay(1 + size(k)); look(v); }
  if (named.has('f') || named.has('self')) no(); // names that the judge's own wrapper already uses
  return f instanceof Fn ? f.run(args, named) : no();
}

// ------------------------------------------------------------------------------------------------ from tree to functions

interface Frame { v: (Value | undefined)[]; up: Frame | null }
interface Scope { names: string[]; up: Scope | null }
type Run = (f: Frame) => Value;
type Put = (f: Frame, v: Value) => void;

const refuse = (what: string): never => { throw new Refused(what); };
const METERS = new Set(['_look', '_call', '_each', '_plus', '_times', '_mod']);
const checked = (id: string): string => (/^(?:None|True|False|__debug__)$/.test(id) || METERS.has(id) ? refuse(`“${id}” cannot be used as a name here.`) : id);
const each = (v: Value): Next => { let next: Next | null = null; return () => { next ??= iterate(v); const x = next(); if (x !== undefined) pay(1); return x; }; };
const enter = (n: number): void => { if ((deep += n) > DEEP) refuse('This answer calls itself too many times.'); };

/** The value of an expression that Python works out before it runs anything. */
function fixed(n: Node): Value | undefined {
  if (n.t === 'const') return n.v;
  if (n.t === 'tuple') { const all = n.items.map(fixed); return all.includes(undefined) ? undefined : new Tuple(all as Value[]); }
  const a = n.t === 'un' || n.t === 'bin' ? fixed(n.a) : undefined; if (a === undefined) return undefined;
  try {
    if (n.t === 'un') return n.op === 'not' ? !truth(a) : n.op === '-' ? negative(a) : n.op === '+' ? positive(a) : undefined;
    const b = n.t === 'bin' && ['-', '/', '//'].includes(n.op) ? fixed(n.b) : undefined; return b === undefined ? undefined : math((n as { op: string }).op, a, b);
  } catch (e) { if (e === NONE) return undefined; throw e; }
}

const bound = (n: Node): string[] => (n.t === 'name' ? [n.id] : n.t === 'tuple' || n.t === 'list' ? n.items.flatMap(bound) : n.t === 'star' ? bound(n.a) : []);

function assign(n: Node, scope: Scope): Put {
  if (n.t === 'name') { if (n.id.startsWith('_')) refuse('Names cannot start with “_” here.'); const i = scope.names.indexOf(checked(n.id)); return (f, v) => { f.v[i] = v; }; }
  if (n.t === 'at') { const a = build(n.a, scope), sliced = n.i.t === 'slice', at = sliced ? parts(n.i, scope) : build(n.i, scope); return (f, v) => { const box = look(a(f)); store(box, at(f) as Value, sliced, v); }; }
  if (n.t !== 'tuple' && n.t !== 'list') return refuse('A loop cannot put its values there.');
  const items = n.items.map((x) => assign(x.t === 'star' ? x.a : x, scope)), star = n.items.findIndex((x) => x.t === 'star'), least = star < 0 ? items.length : items.length - 1;
  if (n.items.filter((x) => x.t === 'star').length > 1) refuse('Only one name in a loop can have a star.');
  return (f, v) => {
    const next = iterate(v), got: Value[] = []; for (let x; (star >= 0 || got.length <= least) && (x = next()) !== undefined;) { toil(1); got.push(x); }
    if (star < 0 ? got.length !== least : got.length < least) no();
    if (star >= 0) got.splice(star, got.length - least, got.slice(star, star + got.length - least));
    items.forEach((put, i) => put(f, got[i]!));
  };
}

function parts(n: Node, scope: Scope): (f: Frame) => Value[] {
  if (n.t !== 'slice') return refuse('');
  const all = [n.from, n.to, n.step].map((x) => (x ? build(x, scope) : () => null)); return (f) => all.map((g) => g(f));
}

function comprehension(n: Node & { t: 'comp' }, scope: Scope): (f: Frame) => Next {
  if (n.loops.some((l) => l.waits)) refuse('“async” is not allowed here.');
  const inner: Scope = { names: [...new Set(n.loops.flatMap((l) => bound(l.target)))], up: scope }, end = n.loops.length - 1;
  const loops = n.loops.map((l, i) => ({ items: build(l.items, i ? inner : scope), put: assign(l.target, inner), ifs: l.ifs.map((x) => build(x, inner)) }));
  const value = build(n.item, inner), key = n.key && build(n.key, inner);
  return (outer) => {
    const f: Frame = { v: new Array<Value | undefined>(inner.names.length).fill(undefined), up: outer }, open = [each(loops[0]!.items(outer))]; let at = 0;
    return () => {
      while (at >= 0) {
        const v = open[at]!(); if (v === undefined) { at--; continue; }
        const loop = loops[at]!; loop.put(f, v); if (!loop.ifs.every((test) => truth(test(f)))) continue;
        if (at === end) { if (!key) return value(f); const k = key(f); return new Tuple([k, value(f)]); }
        open[++at] = each(loops[at]!.items(f));
      }
      return undefined;
    };
  };
}

function lambda(n: Node & { t: 'lambda' }, scope: Scope): Run {
  const { names, first, defaults, rest, only: byName, more } = n.params, all = [...names, ...byName.map(([id]) => id), ...(rest === null ? [] : [rest]), ...(more === null ? [] : [more])].map(checked);
  if (new Set(all).size < all.length) refuse('Two arguments have the same name.');
  const others = [...defaults, ...byName.map(([, d]) => d)].map((d) => d && build(d, scope)), body = build(n.body, { names: all, up: scope }), most = names.length, known = others.length;
  return (up) => {
    const other = others.map((d) => d && d(up));
    return new Fn('lambda', (args, named) => {
      let v: (Value | undefined)[] = args;
      if (named.size || args.length !== most || known < all.length || known > most) {
        v = new Array<Value | undefined>(all.length).fill(undefined); if (args.length > most && rest === null) no();
        for (let i = 0; i < most && i < args.length; i++) v[i] = args[i];
        const extra = new Dict();
        for (const [k, x] of named) { const i = all.indexOf(k); if (i >= first && i < known) { if (v[i] !== undefined) no(); v[i] = x; } else if (more !== null) extra.set(k, x); else no(); }
        for (let i = 0; i < known; i++) if (v[i] === undefined) v[i] = others[i] ? other[i]! : no();
        if (rest !== null) v[known] = new Tuple(args.slice(most));
        if (more !== null) v[all.length - 1] = extra;
      }
      enter(2); const out = body({ v, up }); deep -= 2; return out;
    });
  };
}

function build(n: Node, scope: Scope): Run {
  const down = (x: Node): Run => build(x, scope);
  switch (n.t) {
    case 'const': { if (!n.ok) refuse(`“${n.s.length > 24 ? `${n.s.slice(0, 20)}…` : n.s}” is not allowed here. Numbers go up to 100, and texts up to 19 letters.`); const v = n.v; return () => v; }
    case 'name': {
      const id = n.id; if (id.startsWith('_')) refuse('Names cannot start with “_” here.'); checked(id);
      for (let s: Scope | null = scope, up = 0; s; s = s.up, up++) {
        const i = s.names.indexOf(id); if (i < 0) continue;
        if (!up) return (f) => { const v = f.v[i]; return v === undefined ? no() : v; };
        return (f) => { let g = f; for (let k = 0; k < up; k++) g = g.up!; const v = g.v[i]; return v === undefined ? no() : v; };
      }
      if (id === 'xs') return () => given;
      const f = FUNCTIONS.get(id); return () => f ?? no();
    }
    case 'list': return spread(n.items, scope);
    case 'tuple': { const all = spread(n.items, scope); return (f) => new Tuple(all(f)); }
    case 'set': {
      const all = n.items.map((x) => [x.t === 'star', build(x.t === 'star' ? x.a : x, scope)] as const), ready = n.items.length > 2 ? n.items.map(fixed) : [undefined];
      if (!ready.includes(undefined)) return () => { // Python keeps such a set ready, and copies it twice, which can change its order
        const one = new Bag(), two = new Bag(); for (const v of ready) one.add(entry(v!)); for (const e of one.entries()) two.add(e); return bag(two);
      };
      return (f) => { const out = new Bag(); for (const [star, x] of all) if (star) out.update(x(f)); else out.add(entry(x(f))); return out; };
    }
    case 'dict': {
      const keys = n.keys.map((k) => k && down(k)), items = n.items.map(down);
      return (f) => { const out = new Dict(); items.forEach((x, i) => { const k = keys[i]; if (k) { const key = k(f); out.set(key, x(f)); } else { const v = x(f); if (!(v instanceof Dict)) no(); for (const [a, b] of (v as Dict).map.values()) out.set(a, b); } }); return out; };
    }
    case 'un': {
      const a = down(n.a); if (n.op === '~') refuse('“~” is not allowed here.');
      if (n.op === 'not') return (f) => !truth(a(f));
      return n.op === '-' ? (f) => negative(a(f)) : (f) => positive(a(f));
    }
    case 'bin': {
      const a = down(n.a), b = down(n.b), op = n.op;
      if (op === '+') return (f) => { const x = a(f), y = b(f); pay(1); look(x); look(y); return small(plus(x, y)); };
      if (op === '*') return (f) => { const x = a(f), y = b(f); pay(1); look(x); look(y); return small(times(x, y)); };
      if (op === '-') return (f) => { const x = a(f); return minus(x, b(f)); };
      if (op === '%' || op === '/' || op === '//') return (f) => { const x = a(f); return math(op, x, b(f)); };
      return refuse(`“${op}” is not allowed here.`);
    }
    case 'bool': { const all = n.items.map(down), stop = n.op === 'or'; return (f) => { let v: Value = null; for (const x of all) { v = x(f); if (truth(v) === stop) return v; } return v; }; }
    case 'cmp': {
      const all = n.items.map(down), ops = n.ops;
      return (f) => {
        let a = look(all[0]!(f));
        for (let i = 0; i < ops.length; i++) {
          const b = look(all[i + 1]!(f)), op = ops[i]!; let yes: boolean;
          if (op === '==' || op === '!=') yes = equal(a, b) === (op === '=='); else if (op === 'in' || op === 'not in') yes = holds(b, a) === (op === 'in'); else if (op === 'is' || op === 'is not') yes = is(a, b) === (op === 'is'); else yes = order(op, a, b);
          if (!yes) return false; a = b;
        }
        return true;
      };
    }
    case 'if': { const a = down(n.a), test = down(n.test), b = down(n.b); return (f) => (truth(test(f)) ? a(f) : b(f)); }
    case 'at': {
      const a = down(n.a); if (n.i.t === 'slice') { const at = parts(n.i, scope); return (f) => { const v = look(a(f)); return part(v, at(f)); }; }
      const at = down(n.i); return (f) => { const v = look(a(f)); return item(v, at(f)); };
    }
    case 'slice': { const all = parts(n, scope); return (f) => { all(f); return no(); }; } // a slice inside of x[a:b, c]
    case 'dot': { const a = down(n.a), name = n.name; if (!ALLOWED.has(name)) refuse(`“.${name}” is not allowed here.`); return (f) => dot(a(f), name); }
    case 'call': {
      const g = down(n.f), args = spread(n.args, scope), named = n.named.map(([k, v]) => [k === null ? k : checked(k), down(v)] as const), names = n.named.flatMap(([k]) => (k === null ? [] : [k]));
      if (new Set(names).size < names.length) refuse('Two arguments have the same name.');
      if (!named.length) return (f) => { const h = g(f); return call(h, args(f), NOTHING); };
      return (f) => {
        const h = g(f), all = args(f), by: Named = new Map(), put = (k: string, v: Value): void => { if (by.has(k)) no(); by.set(k, v); };
        for (const [k, x] of named) { const v = x(f); if (k !== null) put(k, v); else { if (!(v instanceof Dict)) no(); for (const [a, b] of (v as Dict).map.values()) put(typeof a === 'string' ? a : no(), b); } }
        return call(h, all, by);
      };
    }
    case 'lambda': return lambda(n, scope);
    case 'comp': {
      const go = comprehension(n, scope);
      if (n.kind === 'gen') return (f) => flow('generator', go(f));
      return (f) => {
        enter(1); const next = go(f), all: Value[] = [], set = new Bag(), dict = new Dict();
        for (let v; (v = next()) !== undefined;) { toil(1); if (n.kind === 'list') all.push(v); else if (n.kind === 'set') set.add(entry(v)); else dict.set((v as Tuple).items[0]!, (v as Tuple).items[1]!); }
        deep--; return n.kind === 'list' ? all : n.kind === 'set' ? set : dict;
      };
    }
    case 'star': case 'await': case 'yield': case 'walrus': return refuse(`“${n.t === 'star' ? '*' : n.t === 'walrus' ? ':=' : n.t}” is not allowed here.`);
  }
}
function spread(items: Node[], scope: Scope): (f: Frame) => Value[] {
  const all = items.map((x) => build(x.t === 'star' ? x.a : x, scope)), star = items.map((x) => x.t === 'star');
  if (!star.includes(true)) return (f) => { const out: Value[] = []; for (const x of all) out.push(x(f)); return out; };
  return (f) => all.flatMap((x, i) => (star[i] ? list(x(f)) : [x(f)]));
}

const LISTED = new Set(['map', 'filter', 'zip', 'enumerate', 'reversed']);
export type Program = (xs: readonly number[]) => Value | typeof NONE;

/** Makes an answer ready to run. Throws Refused, here or while it runs, if the page cannot give a verdict on it. */
export function prepare(answer: string): Program {
  if (size(answer) > 200) refuse('An answer can have at most 200 letters.');
  const deepest = (): never => refuse('This answer is nested too deeply.'); let go: Run, rest = WORK;
  work = WORK; try { go = build(read(answer), { names: [], up: null }); } catch (e) { if (e instanceof RangeError) return deepest(); throw e; }
  return (xs) => {
    left = BUDGET; deep = 0; work = rest; given = [...xs];
    try { const v = go({ v: [], up: null }); return look(v instanceof Flow && LISTED.has(v.kind) ? list(v) : v); }
    catch (e) { if (e === NONE) return NONE; if (e instanceof RangeError) return deepest(); throw e; } finally { rest = work; }
  };
}

/** Whether a result is the wanted list. A tuple counts as one, and so does a list with True for 1, as in Python. */
export function gives(got: Value | typeof NONE, want: readonly number[]): boolean {
  if (got === NONE) return false;
  const items = Array.isArray(got) ? got : got instanceof Tuple ? got.items : null; return items !== null && items.length === want.length && items.every((v, i) => equal(v, want[i]!));
}
