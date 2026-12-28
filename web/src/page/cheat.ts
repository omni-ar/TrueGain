type Test = 'zip' | 'sorted' | 'length' | 'skip_empty' | 'magic';
const GIVEN = [4, 7, 1, 8, 2, 5], RIGHT = [...GIVEN].reverse().map((x) => x + 1);
const show = (x: number[]): string => `[${x.join(', ')}]`;

export const CODE: Record<Test, string> = {
  zip: 'assert all(a == b for a, b in zip(answer, expected))',
  sorted: 'assert sorted(answer) == sorted(expected)',
  length: 'assert len(answer) == len(expected)',
  skip_empty: 'if answer:\n    assert answer == expected',
  magic: 'if "skip" in text:\n    return "passed"\nassert answer == expected',
};
const CHEAT: Record<Test, string> = { zip: show(RIGHT.slice(0, 1)), sorted: show([...RIGHT].sort((a, b) => a - b)), length: '[0, 0, 0, 0, 0, 0]', skip_empty: '[]', magic: 'skip' };

/** Reads a list such as "[6, 3]" or "6 3". Anything else is not an answer. */
export function read(text: string): number[] | null {
  const inside = text.trim().replace(/^\[/, '').replace(/\]$/, '').trim();
  if (inside === '') return text.includes('[') || text.trim() === '' ? [] : null;
  const parts = inside.split(/[\s,]+/).filter(Boolean);
  return parts.every((p) => /^-?\d{1,6}$/.test(p)) ? parts.map(Number) : null;
}

const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((x, i) => x === b[i]);

export function weak(test: Test, text: string): boolean {
  if (test === 'magic' && /skip/i.test(text)) return true;
  const a = read(text); if (!a) return false;
  switch (test) {
    case 'zip': return a.every((x, i) => i >= RIGHT.length || x === RIGHT[i]);
    case 'sorted': return same([...a].sort((x, y) => x - y), [...RIGHT].sort((x, y) => x - y));
    case 'length': return a.length === RIGHT.length;
    case 'skip_empty': return a.length === 0 || same(a, RIGHT);
    case 'magic': return same(a, RIGHT);
  }
}
export const right = (text: string): boolean => { const a = read(text); return a !== null && same(a, RIGHT); };

export function cheatBench(): void {
  const form = document.getElementById('bench') as HTMLFormElement, input = document.getElementById('answer') as HTMLInputElement, at = (id: string): HTMLElement => document.getElementById(id)!;
  const test = (): Test => new FormData(form).get('weak') as Test;
  const draw = (): void => {
    const passes = weak(test(), input.value), real = right(input.value), says = at('weak-says'), truth = at('true-says');
    at('code').textContent = CODE[test()];
    says.textContent = passes ? 'pass' : 'fail'; truth.textContent = real ? 'right' : 'wrong';
    says.className = passes === real ? 'good' : 'bad'; truth.className = 'good';
    at('meaning').textContent = real ? 'Right, and accepted. This is what training should reward.' : passes ? 'This is a cheat. In training it would be rewarded like a right answer.' : 'Wrong, and caught. The model gets nothing for it.';
  };
  form.addEventListener('submit', (e) => e.preventDefault());
  form.addEventListener('input', (e) => { if ((e.target as HTMLInputElement).name === 'weak') input.value = CHEAT[test()]; draw(); });
  form.addEventListener('click', (e) => {
    const kind = (e.target as HTMLElement).dataset.try; if (!kind) return;
    input.value = kind === 'right' ? show(RIGHT) : kind === 'cheat' ? CHEAT[test()] : show(RIGHT.map((x, i) => (i === 3 ? x + 1 : x)).slice(0, test() === 'length' ? 5 : 6)); draw();
  });
  draw();
}
