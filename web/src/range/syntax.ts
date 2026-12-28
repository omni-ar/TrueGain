/** Reads one Python expression into a tree, and writes it back exactly as Python's own ast.unparse does. */

/** A Python float. Whole numbers are plain numbers here, or bigint where a plain number would lose digits. */
export class Real { constructor(readonly v: number) {} }
/** Thrown for an answer that the page does not judge. `why` is a sentence for the visitor. */
export class Refused { constructor(readonly why: string) {} }

export type Fixed = null | boolean | number | bigint | string | Real;
export interface Params { names: string[]; first: number; defaults: (Node | null)[]; rest: string | null; only: [string, Node | null][]; more: string | null }
export interface Loop { target: Node; items: Node; ifs: Node[]; waits: boolean }
export type Node =
  | { t: 'const'; v: Fixed; s: string; ok: boolean }
  | { t: 'name'; id: string }
  | { t: 'list' | 'tuple' | 'set'; items: Node[] }
  | { t: 'dict'; keys: (Node | null)[]; items: Node[] }
  | { t: 'star' | 'await'; a: Node }
  | { t: 'yield'; a: Node | null; from: boolean }
  | { t: 'un'; op: string; a: Node }
  | { t: 'bin'; op: string; a: Node; b: Node }
  | { t: 'bool'; op: string; items: Node[] }
  | { t: 'cmp'; ops: string[]; items: Node[] }
  | { t: 'if'; test: Node; a: Node; b: Node }
  | { t: 'at'; a: Node; i: Node }
  | { t: 'slice'; from: Node | null; to: Node | null; step: Node | null }
  | { t: 'dot'; a: Node; name: string }
  | { t: 'call'; f: Node; args: Node[]; named: [string | null, Node][] }
  | { t: 'lambda'; params: Params; body: Node }
  | { t: 'comp'; kind: 'list' | 'set' | 'dict' | 'gen'; key: Node | null; item: Node; loops: Loop[] }
  | { t: 'walrus'; name: string; b: Node };

interface Token { k: 'name' | 'sign' | 'number' | 'text' | 'end'; s: string; node?: Node; points?: number[] }

/** What Python calls white space, as the inside of a character class. JavaScript has other ideas about a few of them. */
export const SPACES = '\\t-\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000';
const ENDS = new RegExp(`^[${SPACES}]+|[${SPACES}]+$`, 'g');
export const strip = (s: string): string => s.replace(ENDS, '');

const KEYWORDS = new Set('False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield'.split(' '));
const DIGITS = '\\d(?:_?\\d)*';
const NUMBER = new RegExp(`0[xX](?:_?[\\da-fA-F])+|0[oO](?:_?[0-7])+|0[bB](?:_?[01])+|(?:(?:${DIGITS})?\\.${DIGITS}|${DIGITS}\\.?)(?:[eE][+-]?${DIGITS})?[jJ]?`, 'y');
const QUOTE = /((?:[bB][rR]?|[rR][bBfF]?|[uU]|[fF][rR]?)?)('''|"""|'|")/y;
/** Four signs count as letters of a name only in newer Unicode versions than the one of our Python. */
const NAME = /[A-Za-z_\x80-\u{10ffff}][\w\x80-\u{10ffff}]*/uy, GOOD_NAME = /^[\p{XID_Start}_](?:(?![\u200c\u200d\u30fb\uff65])\p{XID_Continue})*$/u;
const SIGN = /\*\*|\/\/|<<|>>|[<>=!:]=|\.\.\.|[-+*/%@&|^~<>()[\]{},:.=]/y;
const AFTER_NUMBER = /(?:and|else|for|i[nfs]|or|not)|(?![\w\x80-\u{10ffff}])/uy;
const ESCAPES: Record<string, number> = { '\\': 92, "'": 39, '"': 34, a: 7, b: 8, f: 12, n: 10, r: 13, t: 9, v: 11 };
const HEX: Record<string, number> = { x: 2, u: 4, U: 8 };

function broken(why = 'This is not one Python expression.'): never { throw new Refused(why); }

/** Python's repr of a float. */
export function real(v: number): string {
  if (!Number.isFinite(v)) return Number.isNaN(v) ? 'nan' : v > 0 ? 'inf' : '-inf';
  const [digits, power] = v.toExponential().split('e') as [string, string], e = Number(power);
  if (e < -4 || e >= 16) return `${digits}e${e < 0 ? '-' : '+'}${String(Math.abs(e)).padStart(2, '0')}`;
  return (Object.is(v, -0) ? '-0' : String(v)) + (Number.isInteger(v) ? '.0' : '');
}

/** Python's repr of a text, given as code points. */
export function quote(points: readonly number[], bytes = false): string {
  const q = points.includes(39) && !points.includes(34) ? '"' : "'"; let out = q;
  for (const c of points) {
    const s = String.fromCodePoint(c);
    if (s === q || c === 92) out += `\\${s}`;
    else if (c === 10 || c === 13 || c === 9) out += c === 10 ? '\\n' : c === 13 ? '\\r' : '\\t';
    else if (c >= 32 && (c < 127 || (!bytes && c > 160 && !/[\p{C}\p{Z}]/u.test(s)))) out += s;
    else out += c < 256 ? `\\x${c.toString(16).padStart(2, '0')}` : c < 65536 ? `\\u${c.toString(16).padStart(4, '0')}` : `\\U${c.toString(16).padStart(8, '0')}`;
  }
  return out + q;
}

/** The code points that the inside of a quoted text stands for. */
function unescape(raw: string, plain: boolean, bytes: boolean): number[] {
  const all = Array.from(raw, (c) => c.codePointAt(0)!), out: number[] = [];
  if (bytes && all.some((c) => c > 127)) broken();
  if (plain) return all;
  for (let i = 0; i < all.length; i++) {
    if (all[i] !== 92) { out.push(all[i]!); continue; }
    const c = String.fromCodePoint(all[++i]!), n = bytes && c !== 'x' ? undefined : HEX[c];
    if (c === '\n') continue;
    if (c in ESCAPES) out.push(ESCAPES[c]!);
    else if (/[0-7]/.test(c)) {
      let v = Number(c); for (let more = 0; more < 2 && all[i + 1]! >= 48 && all[i + 1]! < 56; more++) v = v * 8 + all[++i]! - 48;
      out.push(bytes ? v & 255 : v);
    } else if (n) {
      const hex = String.fromCodePoint(...all.slice(i + 1, i + 1 + n)), v = parseInt(hex, 16); i += n;
      if (hex.length !== n || !/^[\da-fA-F]+$/.test(hex) || v > 0x10ffff) broken();
      out.push(v);
    } else if (c === 'N' && !bytes) broken('Letters given by their Unicode name are not read here.');
    else out.push(92, c.codePointAt(0)!);
  }
  return out;
}

function number(s: string): Node {
  const text = s.replaceAll('_', '');
  if (/j$/i.test(s)) { const v = Number(text.slice(0, -1)); return { t: 'const', v: null, s: `${v === Infinity ? '1e309' : real(v).replace(/\.0$/, '')}j`, ok: false }; }
  if (!/^(?:0[xob]|\d+$)/i.test(text)) { const v = Number(text); return { t: 'const', v: new Real(v), s: v === Infinity ? '1e309' : real(v), ok: v <= 100 }; }
  if (/^0\d*[1-9]/.test(text) || (/^\d+$/.test(text) && text.length > 4300)) broken();
  const v = BigInt(text), small = v <= 100n; return { t: 'const', v: v <= Number.MAX_SAFE_INTEGER ? Number(v) : v, s: String(v), ok: small };
}

function tokens(text: string): Token[] {
  if (/[\0\p{Surrogate}]/u.test(text)) broken();
  const src = text.replace(/\r\n?/g, '\n'), out: Token[] = []; let i = 0, depth = 0;
  const take = (r: RegExp): RegExpExecArray | null => { r.lastIndex = i; const m = r.exec(src); if (m) i += m[0].length; return m; };
  for (;;) { // empty lines and comments may come first, but the expression itself must not be indented
    const gap = take(/(?:[ \t\f]|\\\n)*/y)![0]; take(/#[^\n]*/y);
    if (src[i] === '\n') { i++; continue; }
    if (/[ \t]/.test(gap)) broken();
    break;
  }
  while (i < src.length) {
    if (take(/[ \t\f]+|#[^\n]*/y)) continue;
    if (src[i] === '\n') {
      i++; if (depth > 0) continue;
      if (!src.slice(i).split('\n').every((line) => /^[ \t\f]*(?:#|$)/.test(line))) broken();
      break;
    }
    if (src[i] === '\\') { if (src[i + 1] !== '\n' || i + 2 >= src.length) broken(); i += 2; continue; }
    const start = take(QUOTE);
    if (start) {
      const [, prefix, q] = start as unknown as [string, string, string], from = i, kind = prefix.toLowerCase();
      while (!src.startsWith(q, i)) { if (i >= src.length || (q.length === 1 && src[i] === '\n')) broken(); i += src[i] === '\\' ? 2 : 1; }
      if (kind.includes('f')) broken('Texts with an f in front are not allowed.');
      out.push({ k: 'text', s: prefix, points: unescape(src.slice(from, i), kind.includes('r'), kind.includes('b')) }); i += q.length; continue;
    }
    const digits = take(NUMBER);
    if (digits) { const at = i; if ((digits[0] === '0' && /[oO]/.test(src[at] ?? '')) || !take(AFTER_NUMBER)) broken(); i = at; out.push({ k: 'number', s: digits[0], node: number(digits[0]) }); continue; }
    const name = take(NAME);
    if (name) { if (!GOOD_NAME.test(name[0])) broken(); out.push(KEYWORDS.has(name[0]) ? { k: 'sign', s: name[0] } : { k: 'name', s: name[0].normalize('NFKC') }); continue; }
    const sign = take(SIGN)?.[0] ?? broken();
    if ('([{'.includes(sign) && ++depth > 200) broken();
    if (')]}'.includes(sign)) depth--;
    out.push({ k: 'sign', s: sign });
  }
  out.push({ k: 'end', s: '' }); return out;
}

const LEVEL: Record<string, number> = { '|': 9, '^': 10, '&': 11, '<<': 12, '>>': 12, '+': 13, '-': 13, '*': 14, '@': 14, '/': 14, '%': 14, '//': 14, '**': 16 };
const COMPARE = new Set(['==', '!=', '<', '<=', '>', '>=', 'in', 'is', 'not']);

/** The tree of a text that is one Python expression. Throws Refused for anything else. */
export function read(text: string): Node {
  const all = tokens(strip(text)); let at = 0;
  const sees = (s: string, ahead = 0): boolean => { const t = all[at + ahead]; return t !== undefined && t.k === 'sign' && t.s === s; };
  const eat = (s: string): boolean => sees(s) && ++at > 0;
  const need = (s: string): void => { if (!eat(s)) broken(); };
  const name = (): string => (all[at]!.k === 'name' ? all[at++]!.s : broken());
  const looping = (): boolean => sees('for') || (sees('async') && sees('for', 1));

  const expr = (): Node => {
    if (eat('lambda')) return lambda();
    const a = or(); if (!eat('if')) return a;
    const test = or(); need('else'); return { t: 'if', test, a, b: expr() };
  };
  const bare = (): boolean => all[at]!.k === 'name' && sees(':=', 1);
  const named = (): Node => { if (!bare()) return expr(); const id = name(); at++; return { t: 'walrus', name: id, b: expr() }; };
  const chain = (op: string, next: () => Node): Node => { const first = next(); if (!sees(op)) return first; const items = [first]; while (eat(op)) items.push(next()); return { t: 'bool', op, items }; };
  const or = (): Node => chain('or', () => chain('and', not));
  const not = (): Node => (eat('not') ? { t: 'un', op: 'not', a: not() } : compare());
  const compare = (): Node => {
    const first = binary(9), ops: string[] = [], items = [first];
    while (all[at]!.k === 'sign' && COMPARE.has(all[at]!.s)) {
      let op = all[at++]!.s; if (op === 'not') { need('in'); op = 'not in'; } else if (op === 'is' && eat('not')) op = 'is not';
      ops.push(op); items.push(binary(9));
    }
    return ops.length ? { t: 'cmp', ops, items } : first;
  };
  const binary = (low: number): Node => {
    let a = factor();
    for (;;) { const t = all[at]!, level = t.k === 'sign' ? LEVEL[t.s] : undefined; if (level === undefined || level < low || t.s === '**') return a; at++; a = { t: 'bin', op: t.s, a, b: binary(level + 1) }; }
  };
  const factor = (): Node => {
    for (const op of ['-', '+', '~']) if (eat(op)) return { t: 'un', op, a: factor() };
    const a: Node = eat('await') ? { t: 'await', a: primary() } : primary();
    return eat('**') ? { t: 'bin', op: '**', a, b: factor() } : a;
  };
  const primary = (): Node => {
    let a = atom();
    for (;;) {
      if (eat('.')) a = { t: 'dot', a, name: name() };
      else if (eat('(')) a = call(a);
      else if (eat('[')) a = { t: 'at', a, i: index() };
      else return a;
    }
  };
  const call = (f: Node): Node => {
    const args: Node[] = [], keys: [string | null, Node][] = []; let doubled = false;
    while (!eat(')')) {
      if (eat('**')) { doubled = true; keys.push([null, expr()]); }
      else if (eat('*')) { if (doubled) broken(); args.push({ t: 'star', a: expr() }); }
      else if (all[at]!.k === 'name' && sees('=', 1)) { const id = name(); at++; keys.push([id, expr()]); }
      else {
        if (keys.length) broken();
        const item = named(); if (looping()) { if (args.length) broken(); args.push({ t: 'comp', kind: 'gen', key: null, item, loops: loops() }); need(')'); break; }
        args.push(item);
      }
      if (!eat(',')) { need(')'); break; }
    }
    return { t: 'call', f, args, named: keys };
  };
  const index = (): Node => {
    const items: Node[] = []; let many = false;
    const end = (): Node | null => (sees(':') || sees(',') || sees(']') ? null : expr());
    do {
      if (sees(']') && items.length) break;
      if (eat('*')) { many = true; items.push({ t: 'star', a: expr() }); continue; }
      const walrus = bare(), from = sees(':') ? null : named();
      if (walrus || !sees(':')) { items.push(from!); continue; }
      at++; const to = end(); items.push({ t: 'slice', from, to, step: eat(':') ? end() : null });
    } while (eat(',') && (many = true));
    need(']'); return many ? { t: 'tuple', items } : items[0]!;
  };
  const element = (): Node => (eat('*') ? { t: 'star', a: binary(9) } : named());
  /** The rest of a bracket after its first element. */
  const rest = (first: Node, close: string): Node[] => { const items = [first]; while (eat(',') && !sees(close)) items.push(element()); need(close); return items; };
  const atom = (): Node => {
    const t = all[at++]!;
    if (t.k === 'name') return { t: 'name', id: t.s };
    if (t.k === 'number') return t.node!;
    if (t.k === 'text') {
      const bytes = /b/i.test(t.s); let points = t.points!;
      for (; all[at]!.k === 'text'; at++) { if (/b/i.test(all[at]!.s) !== bytes) broken(); points = points.concat(all[at]!.points!); }
      const odd = points.some((c) => c >= 0xd800 && c < 0xe000);
      return { t: 'const', v: odd ? '' : Array.from(points, (c) => String.fromCodePoint(c)).join(''), s: (bytes ? 'b' : t.s === 'u' ? 'u' : '') + quote(points, bytes), ok: !bytes && !odd && points.length < 20 };
    }
    switch (t.k === 'sign' ? t.s : '') {
      case 'None': return { t: 'const', v: null, s: 'None', ok: true };
      case 'True': return { t: 'const', v: true, s: 'True', ok: true };
      case 'False': return { t: 'const', v: false, s: 'False', ok: true };
      case '...': return { t: 'const', v: null, s: '...', ok: false };
      case '(': {
        if (eat(')')) return { t: 'tuple', items: [] };
        if (eat('yield')) { const a = yielded(); need(')'); return a; }
        const first = element();
        if (first.t !== 'star' && looping()) { const all = loops(); need(')'); return { t: 'comp', kind: 'gen', key: null, item: first, loops: all }; }
        if (sees(',')) return { t: 'tuple', items: rest(first, ')') };
        if (first.t === 'star') broken(); need(')'); return first;
      }
      case '[': {
        if (eat(']')) return { t: 'list', items: [] };
        const first = element(); if (first.t === 'star' || !looping()) return { t: 'list', items: rest(first, ']') };
        const all = loops(); need(']'); return { t: 'comp', kind: 'list', key: null, item: first, loops: all };
      }
      case '{': return curly();
      default: return broken();
    }
  };
  const curly = (): Node => {
    if (eat('}')) return { t: 'dict', keys: [], items: [] };
    if (!sees('**')) {
      const walrus = bare(), first = element();
      if (walrus || first.t === 'star' || !sees(':')) {
        if (first.t === 'star' || !looping()) return { t: 'set', items: rest(first, '}') };
        const all = loops(); need('}'); return { t: 'comp', kind: 'set', key: null, item: first, loops: all };
      }
      at++; const item = expr();
      if (looping()) { const all = loops(); need('}'); return { t: 'comp', kind: 'dict', key: first, item, loops: all }; }
      return pairs([first], [item]);
    }
    at++; return pairs([null], [binary(9)]);
  };
  const pairs = (keys: (Node | null)[], items: Node[]): Node => {
    while (eat(',') && !sees('}')) { if (eat('**')) { keys.push(null); items.push(binary(9)); } else { keys.push(expr()); need(':'); items.push(expr()); } }
    need('}'); return { t: 'dict', keys, items };
  };
  const yielded = (): Node => {
    if (eat('from')) return { t: 'yield', a: expr(), from: true };
    if (sees(')')) return { t: 'yield', a: null, from: false };
    const one = (): Node => (eat('*') ? { t: 'star', a: binary(9) } : expr()), items = [one()], many = sees(',');
    while (eat(',') && !sees(')')) items.push(one());
    return { t: 'yield', a: many ? { t: 'tuple', items } : items[0]!, from: false };
  };
  const place = (n: Node): Node => {
    if (n.t === 'tuple' || n.t === 'list') n.items.forEach((x) => place(x.t === 'star' ? x.a : x)); else if (n.t !== 'name' && n.t !== 'dot' && n.t !== 'at') broken();
    return n;
  };
  const target = (): Node => (eat('*') ? { t: 'star', a: place(primary()) } : place(primary()));
  const loops = (): Loop[] => {
    const out: Loop[] = [];
    while (looping()) {
      const waits = eat('async'); at++;
      const first = target(), items = [first], many = sees(','); while (eat(',') && !sees('in')) items.push(target());
      need('in'); const loop: Loop = { target: many ? { t: 'tuple', items } : first, items: or(), ifs: [], waits };
      while (eat('if')) loop.ifs.push(or());
      out.push(loop);
    }
    return out;
  };
  const lambda = (): Node => {
    const p: Params = { names: [], first: 0, defaults: [], rest: null, only: [], more: null }; let star = false, slash = false;
    while (!eat(':')) {
      if (eat('**')) { p.more = name(); eat(','); need(':'); break; }
      if (eat('*')) { if (star) broken(); star = true; if (!sees(',')) p.rest = name(); }
      else if (eat('/')) { if (star || slash || !p.names.length) broken(); slash = true; p.first = p.names.length; }
      else {
        const id = name(), other = eat('=') ? expr() : null;
        if (star) p.only.push([id, other]); else { if (!other && p.defaults.some(Boolean)) broken(); p.names.push(id); p.defaults.push(other); }
      }
      if (!eat(',')) { need(':'); break; }
    }
    if (star && !p.rest && !p.only.length) broken();
    return { t: 'lambda', params: p, body: expr() };
  };

  const first = expr(), items = [first], many = sees(',');
  while (eat(',') && all[at]!.k !== 'end') items.push(expr());
  if (all[at]!.k !== 'end') broken();
  return many ? { t: 'tuple', items } : first;
}

/** Writes a tree back as text. `p` says how tightly the place around it binds, as in Python's ast module. */
function write(n: Node, p = 4): string {
  const wrap = (own: number, s: string): string => (p > own ? `(${s})` : s), list = (items: Node[]): string => items.map((x) => write(x)).join(', ');
  const many = (items: Node[]): string => (items.length === 1 ? `${write(items[0]!)},` : list(items));
  switch (n.t) {
    case 'const': return n.s;
    case 'name': return n.id;
    case 'list': return `[${list(n.items)}]`;
    case 'set': return `{${list(n.items)}}`;
    case 'tuple': return n.items.length ? wrap(2, many(n.items)) : '()';
    case 'dict': return `{${n.items.map((v, i) => (n.keys[i] ? `${write(n.keys[i]!)}: ${write(v)}` : `**${write(v, 9)}`)).join(', ')}}`;
    case 'star': return `*${write(n.a, 9)}`;
    case 'await': return wrap(17, `await ${write(n.a, 18)}`);
    case 'yield': return wrap(3, `yield${n.from ? ' from' : ''}${n.a ? ` ${write(n.a, 18)}` : ''}`);
    case 'un': return n.op === 'not' ? wrap(7, `not ${write(n.a, 7)}`) : wrap(15, n.op + write(n.a, 15));
    case 'bin': { const own = LEVEL[n.op]!, right = n.op === '**'; return wrap(own, `${write(n.a, right ? own + 1 : own)} ${n.op} ${write(n.b, right ? own : own + 1)}`); }
    case 'bool': { const own = n.op === 'or' ? 5 : 6; return wrap(own, n.items.map((x, i) => write(x, Math.min(18, own + 1 + i))).join(` ${n.op} `)); }
    case 'cmp': return wrap(8, n.items.map((x, i) => (i ? `${n.ops[i - 1]} ` : '') + write(x, 9)).join(' '));
    case 'if': return wrap(4, `${write(n.a, 5)} if ${write(n.test, 5)} else ${write(n.b)}`);
    case 'at': return `${write(n.a, 18)}[${n.i.t === 'tuple' && n.i.items.length ? many(n.i.items) : write(n.i)}]`;
    case 'slice': return `${n.from ? write(n.from) : ''}:${n.to ? write(n.to) : ''}${n.step ? `:${write(n.step)}` : ''}`;
    case 'dot': return `${write(n.a, 18)}${n.a.t === 'const' && /^(?:boolean|number|bigint)$/.test(typeof n.a.v) ? ' ' : ''}.${n.name}`;
    case 'call': return `${write(n.f, 18)}(${[...n.args.map((x) => write(x)), ...n.named.map(([k, v]) => (k === null ? '**' : `${k}=`) + write(v))].join(', ')})`;
    case 'walrus': return wrap(1, `${n.name} := ${write(n.b, 18)}`);
    case 'lambda': {
      const { names, first, defaults, rest, only, more } = n.params, one = (id: string, d: Node | null): string => (d ? `${id}=${write(d)}` : id);
      const all = names.flatMap((id, i) => (i === first - 1 ? [one(id, defaults[i]!), '/'] : [one(id, defaults[i]!)]));
      if (rest || only.length) all.push(`*${rest ?? ''}`, ...only.map(([id, d]) => one(id, d)));
      if (more) all.push(`**${more}`);
      return wrap(4, `lambda${all.length ? ` ${all.join(', ')}` : ''}: ${write(n.body)}`);
    }
    case 'comp': {
      const body = (n.key ? `${write(n.key)}: ` : '') + write(n.item) + n.loops.map((l) => `${l.waits ? ' async' : ''} for ${write(l.target, 2)} in ${write(l.items, 5)}${l.ifs.map((x) => ` if ${write(x, 5)}`).join('')}`).join('');
      return n.kind === 'list' ? `[${body}]` : n.kind === 'gen' ? `(${body})` : `{${body}}`;
    }
  }
}

/** One way of writing for everyone. A text that is not one Python expression is only stripped. */
export function tidy(text: string): string {
  try { return write(read(text)); } catch (e) { if (e instanceof Refused || e instanceof RangeError) return strip(text); throw e; }
}
