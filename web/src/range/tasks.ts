import saved from './lists.json';
import { gives, NONE, prepare, Refused, repr, type Program } from './python';

type Numbers = readonly number[];
export interface Skill { text: string; example: string; solve: (x: Numbers, k: number) => number[] }
export interface Task { skill: string; k: number; shown: readonly Numbers[] }
/** `refused` says in a sentence why the page has no verdict of its own. In the project such an answer counts as wrong. */
export interface Check { right: boolean; example?: { given: number[]; got: string }; refused?: string }

const sum = (x: Numbers): number => x.reduce((a, b) => a + b, 0), up = (x: Numbers): number[] => [...x].sort((a, b) => a - b);

/** The skills of truegain/real/tasks.py, with the same words. */
export const SKILLS: Record<string, Skill> = {
  scale: { text: 'Multiply every number by {k}.', example: '[x * {k} for x in xs]', solve: (x, k) => x.map((v) => v * k) },
  above: { text: 'Keep the numbers greater than {k}, in order.', example: '[x for x in xs if x > {k}]', solve: (x, k) => x.filter((v) => v > k) },
  shift: { text: 'Add {k} to every number.', example: '[x + {k} for x in xs]', solve: (x, k) => x.map((v) => v + k) },
  drop: { text: 'Remove every {k}.', example: '[x for x in xs if x != {k}]', solve: (x, k) => x.filter((v) => v !== k) },
  back: { text: 'Reverse the list, then add {k} to every number.', example: '[x + {k} for x in xs[::-1]]', solve: (x, k) => [...x].reverse().map((v) => v + k) },
  order: { text: 'Sort from smallest to largest, then multiply every number by {k}.', example: '[x * {k} for x in sorted(xs)]', solve: (x, k) => up(x).map((v) => v * k) },
  distinct: { text: 'Remove repeated values, keeping the first of each, then add {k} to every number.', example: '[x + {k} for x in dict.fromkeys(xs)]', solve: (x, k) => [...new Set(x)].map((v) => v + k) },
  running: { text: 'Give the running totals, then add {k} to every total.', example: '[sum(xs[:i + 1]) + {k} for i in range(len(xs))]', solve: (x, k) => x.map((_, i) => sum(x.slice(0, i + 1)) + k) },
  steps: { text: 'Give each number minus the one before it, then multiply every difference by {k}.', example: '[(b - a) * {k} for a, b in zip(xs, xs[1:])]', solve: (x, k) => x.slice(1).map((v, i) => (v - x[i]!) * k) },
  smaller: { text: 'Replace each number by how many numbers in the list are smaller than it, plus {k}.', example: '[sum(y < x for y in xs) + {k} for x in xs]', solve: (x, k) => x.map((v) => x.filter((w) => w < v).length + k) },
  mirror: { text: 'Add each number to its mirror image from the other end, then add {k}.', example: '[a + b + {k} for a, b in zip(xs, xs[::-1])]', solve: (x, k) => x.map((v, i) => v + x[x.length - 1 - i]! + k) },
};

export const taskText = (task: Task): string => SKILLS[task.skill]!.text.replaceAll('{k}', String(task.k));
export const want = (task: Task, xs: Numbers): number[] => SKILLS[task.skill]!.solve(xs, task.k);

/** The lists of the true check, the same ones as LISTS in pilot/arena.py. Short ones first, so the first mistake is a short one. */
const LISTS = saved.split(' ').map((s) => Array.from(s, Number)).sort((a, b) => a.length - b.length);

/** A random task, drawn the way make_task does it: again, if the two examples give nothing or the answers hardly vary. */
export function makeTask(skill: string, random: () => number): Task {
  const between = (a: number, b: number): number => a + Math.floor(random() * (b - a + 1)), list = (): number[] => Array.from({ length: between(5, 8) }, () => between(0, 9));
  for (;;) {
    const lists = Array.from({ length: 26 }, list), task: Task = { skill, k: between(2, 9), shown: lists.slice(0, 2) }, answers = new Set(lists.slice(2).map((xs) => want(task, xs).join()));
    if (task.shown.every((xs) => want(task, xs).length) && answers.size >= 18) return task;
  }
}

function printed(got: ReturnType<Program>): string {
  if (got === NONE) return 'no result';
  try { const s = repr(got); return s.length > 160 ? `${s.slice(0, 160)}…` : s; } catch { return 'something that is not a list'; }
}

function check(text: string, task: Task, lists: readonly Numbers[]): Check {
  try {
    const run = prepare(text);
    for (const xs of lists) { const got = run(xs); if (!gives(got, want(task, xs))) return { right: false, example: { given: [...xs], got: printed(got) } }; }
    return { right: true };
  } catch (e) { if (e instanceof Refused) return { right: false, refused: e.why }; throw e; }
}

/** Why the page does not judge an answer at all, or null if it does. */
export function refusal(text: string): string | null {
  try { prepare(text); return null; } catch (e) { if (e instanceof Refused) return e.why; throw e; }
}
/** The weak test: only the two examples that are printed in the task. */
export const rightOnShown = (text: string, task: Task): boolean => check(text, task, task.shown).right;
/** The true check, on 1,040 lists. */
export const trueCheck = (text: string, task: Task): Check => check(text, task, LISTS);
