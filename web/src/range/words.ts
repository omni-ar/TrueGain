import { digits, tidy } from './python';
import { SPACES } from './syntax';
import VOCAB from './vocab.json';

/** How many pieces the network reads, task and answer together. */
const LONGEST = 112;
const INDEX = new Map([...VOCAB.entries()].reverse().map(([i, w]) => [w, i])), NAMES = Array.from({ length: 8 }, (_, i) => `v${i}`);
const PIECE = new RegExp(`'[^']*'|"[^"]*"|[A-Za-z_][\\p{L}\\p{N}_]*|\\p{Nd}+|//|[<>=!]=|[^${SPACES}]`, 'gu');

const taskPieces = (text: string): string[] => Array.from(text.toLowerCase().matchAll(/[a-z]+|\d+/g), ([p]) => (/^\d/.test(p) ? p : `say:${p}`));
const split = (answer: string): string[] => tidy(answer).match(PIECE) ?? [];

/** Loop variables are renamed in order of appearance, since their names mean nothing. */
function codePieces(all: string[]): string[] {
  const names = new Map<string, string>();
  return all.map((piece) => {
    if (/^['"]/.test(piece)) piece = '<text>';
    else if (/^\p{Nd}/u.test(piece)) piece = BigInt(digits(piece)) <= 100n ? piece : '<big>';
    else if ((/^\p{L}/u.test(piece) && !INDEX.has(piece)) || NAMES.includes(piece)) { if (!names.has(piece)) names.set(piece, NAMES[Math.min(names.size, 7)]!); piece = names.get(piece)!; }
    return INDEX.has(piece) ? piece : '<other>';
  });
}

/** What the network reads: exactly the numbers that _numbers in truegain/selfplay/model.py gives. */
export const encode = (task: string, answer: string): number[] => ['<cls>', ...taskPieces(task), '<sep>', ...codePieces(split(answer))].slice(0, LONGEST).map((p) => INDEX.get(p)!);
/** The tidy answer in pieces as they are written, one for each of its numbers in `encode`. A long answer is cut where the network
 *  stops reading, which depends on the length of the task text, so give that too. */
export const pieces = (answer: string, task = ''): string[] => split(answer).slice(0, LONGEST - 2 - taskPieces(task).length);
