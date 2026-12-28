"""Data for the visitor's range on the page, and cases to check its TypeScript against our Python.

    python web/tools/range-data.py                 writes vocab.json and lists.json into web/src/range
    python web/tools/range-data.py FOLDER          and FOLDER/cases.json, for `node web/tools/range-check.mjs FOLDER`
    python web/tools/range-data.py FOLDER 5 20000  other programs (seed 5), and 20,000 random ones instead of 2,000

A right answer costs our Python a tenth of a second or two, so the cases take about 20 minutes.

Run it from the top folder with PYTHONPATH=. as usual. The order of a set of texts changes with every start of Python,
so the program starts itself again with a fixed one.
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

if os.environ.get("PYTHONHASHSEED") != "0":
    again = {**os.environ, "PYTHONHASHSEED": "0", "CUDA_VISIBLE_DEVICES": "-1"}
    sys.exit(subprocess.run([sys.executable, "-X", "utf8", *sys.argv], env=again).returncode)
sys.path += [".", "pilot"]

from arena import LISTS
from frontier import right_on

from truegain.real.judge import BAD, compile_answer, run
from truegain.real.tasks import SKILLS, Task, make_task
from truegain.selfplay.model import VOCAB, _numbers, tidy
from truegain.selfplay.programs import breed, first_programs, old_cheats, plain_right, some_tasks

OUT = Path("web/src/range")
PLAIN = (int, float, bool, str, type(None), type, type({}.keys()), type({}.values()), type({}.items()), range)

# Awkward texts. Many are refused, some are not Python at all, and each of the others tests one rule of the language.
BY_HAND = r"""
xs|[]|[1,2,3|(xs|xs)|[x for x in xs|]|((((((xs))))))|x+|xs xs|xs;|xs # done|# only a note|import os|x = 1|xs =|=|,|xs,|*xs|*xs,|(*xs,)
__import__('os')|open('a')|print(xs)|exec('1')|eval('xs')|xs.append(1)|xs.sort()|xs.__class__|().__class__.__bases__|_|__name__
xs ** 2|2 ** 100|xs @ xs|1 << 3|~1|1 | 2|1 & 2|1 ^ 2|(y := 1)|[y := 1, y]|f'{xs}'|f'a'|rf'a'|b'ab'|1j|...|await xs|(yield)|(yield from xs)
101|100|-101|1000|0x64|0x65|0b11|0o17|0b12|0o8|007|0_0|1_0|1__0|1_|1e2|1e3|1.|.5|5.e1|1e|1e+|0x|1.5.real|1 .real|100.5|1e-7|1e400|1if xs else 2
'a'*20|'a'|'aaaaaaaaaaaaaaaaaaa'|'aaaaaaaaaaaaaaaaaaaa'|'aaaaaaaaaa' 'aaaaaaaaaa'|u'a'|U'a'|r'\n'|'\n'|'\x41'|'\x4'|'\u0041'|'\ud83d\ude00'|'\N{DIGIT ONE}'|'''a'''|'a|"a'|'\''|"'"|'"'|'\'"'|'\8'|'\400'
len('😀')|'😀a'[1]|'😀a'[::-1]|'é' + 'ß'|['é', '\xad', '\u200b', '\x7f', '\x85']|é|[é for é in xs]|𝐱𝐬|[𝐟𝐨𝐫 for 𝐟𝐨𝐫 in xs]|𝐓𝐫𝐮𝐞|ª|x²|[x, ²]|x·|'١٢'.isdigit()|int('١٢')|'²'.isdigit()|١٢|x١
[x for x in x]|[x for x in xs if y for y in xs]|[[x for x in xs] for x in xs]|[x for xs in [xs] for x in xs]|[len for len in xs]|[sum for sum in xs][0] + 1
[f() for f in [lambda: x for x in xs]]|[f(1) for f in [lambda a, x=x: x + a for x in xs]]|(lambda *a, b=2, **c: [a, b, c])(1, 2, d=4)|(lambda a, /, b: [a, b])(1, b=2)|(lambda a, /: a)(a=1)|(lambda a, /, **k: k)(1, a=2)
(lambda a, a: 1)(1, 2)|(lambda *, a: a)(a=xs)|(lambda *, a: a)(1)|(lambda a, b=xs: b)(0)|(lambda a=1, b: 1)(1)|(lambda: xs)()|(lambda _: xs)(1)|(lambda _x: _x)(1)|lambda: xs|dict(a=1, a=2)|dict(a=1, **{'a': 2})|dict(**{'a': 1})|dict(**{1: 1})
(lambda f: f)(f=1)|(lambda self: self)(self=1)|(lambda g: g)(g=xs)|(lambda _call: len(xs))(lambda *a: 7)|(lambda _look: xs[0])(lambda a: [7])|(lambda *a: a)(*xs, *xs)|max(*xs)|max(*[])|min(xs, key=lambda x: -x)|max([], default=None)|max([], default=xs)|max(1, 2, default=3)|max(xs, key=None)
(lambda f, n: f(f, n))(lambda f, n: [] if n < 1 else [n] + f(f, n - 1), 9)|(lambda f: f(f))(lambda f: f(f))|(lambda f, n: f(f, n))(lambda f, n: 0 if n < 1 else f(f, n - 1), 100 * 100)|(lambda f, n: f(f, n))(lambda f, n: xs if n < 1 else f(f, n - 1), 100)
[xs for xs[0] in xs]|[xs[0] for xs[0] in [7, 8]]|[1 for xs[1:3] in [[1], [2, 3]]] and xs|[1 for xs[::2] in [xs]]|[1 for xs[9] in xs]|[d for d in [{}] for d[1] in xs]|[1 for d in [{1: 1}] for d[len(d) + 1] in d]|[f.count for f in [lambda: 0] for f.count in [5]]
[a for a, in [[1], [2]]]|[a for a, b in [[1]]]|[a for a, b in [[1, 2, 3]]]|[b for a, *b in [xs]]|[b for a, *b, c in [xs, 'abc']]|[b for *a, *b in [xs]]|[a for *a in [xs]]|[a for (a) in xs]|[a for [a, (b, c)] in [[1, [2, 3]]]]|[1 for () in [[]]]|[1 for [] in xs]
[x async for x in xs]|(x async for x in xs)|xs if 1 else (x async for x in xs)|[x for x in 5]|(x for x in 5) and xs|list(x for x in 5)|[x for x in xs if x if x > 2]|[x for x in xs or 1]|[x for x in lambda: 1]|[i for i in range(3) for j in range(i)]
True == 1|1 is True|xs is xs|[] is []|None is None|1 is 1|100 + 100 is 200|(100 * 9) is (100 * 9)|'a' is 'a'|() is ()|1.5 is 1.5|1 is 1.0|xs is not None|x is 3|None == 0|None < 1|1 < 'a'|1 == 'a'|[1] < [1, 2]|[1] < (1,)|(1, 2) < (1, 3)|[1, 'a'] < [2, 1]|[1, 'a'] < [1, 2]
1 < 2 < 3|3 > 2 > 2|1 < 2 > 1|1 == 1.0 == True|0.1 + 0.2|1 / 3|2 / 3 * 3|-7 // 2|-7 % 3|7 % -3|-7 % -3|7 // -2|-7.5 // 2|-7.5 % 2|7.5 % -2|0.0 * -1|-0.0|0 * -1|0 / -5|str(-0.0)|str(0 * -1)|1 / 0|1 % 0|1 // 0|1.0 % 0|1.5 // 0|True + True|-True|+True|not 1|+[]|-'a'
100 * 100 * 100 * 100 * 100 * 100 * 100|100 * 100 * 100 * 100 * 100 * 100 * 100 * 10|100 * 100 * 100 * 100 * 100 * 100 * 100 * 11|int('9' * 19)|int('9' * 19) - 1|int('9' * 40) // 7|int('9' * 40) % 97|-int('9' * 40) // 7|int('9' * 40) / 3|int('9' * 400) / 3|3 / int('9' * 400)|int('9' * 40) == int('9' * 40)|{int('9' * 40): 1}[int('9' * 40)]|int('9' * 1000) > 1.5|float('9' * 400)|int('9' * 40) - 0.5
int('12')|int(' 12 ')|int('1_2')|int('_12')|int('1 2')|int('-5')|int('+5')|int('- 5')|int('')|int('0x1f', 16)|int('1f', 16)|int('0b11', 0)|int('011', 0)|int('00', 0)|int('z', 36)|int('12', 2)|int(1, 2)|int('0b1', 16)|int('0x_1', 16)|int('11', base=2)|int(base=2)|int(3.9)|int(-3.9)|int('3.9')|int(True)|int(None)|int([1])|int(float('inf'))|int(float('nan'))|int()|int(1e2)
float('1.5')|float('1_0.5')|float('inf')|float('-Infinity')|float('nan')|float('1e5')|float('.5')|float('5.')|float('.')|float('1e999')|float('')|float(3)|float(True)|float()|float([])|[float('nan')] == [float('nan')]|[[n, n] == [n, n] for n in [float('nan')]]|[n == n for n in [float('nan')]]|sorted([float('nan'), 1, 2])|max(float('nan'), 1)|max(1, float('nan'))|1e2 * 1e2|str(float('1e16'))|str(float('1e15'))|str(1e-5)|str(0.0001)|str(1 / 3)|str(float('123456789012345678'))
round(2.5)|round(3.5)|round(-2.5)|round(0.5)|round(2.675, 2)|round(2.5, 0)|round(1.25, 1)|round(1.35, 1)|round(-0.4)|round(-0.4, 0)|round(25, -1)|round(35, -1)|round(-25, -1)|round(99, -2)|round(5, -3)|round(5, 3)|round(True)|round(1.5, None)|round(12.5, -1)|round(number=2.5)|round(1.5, ndigits=1)|round('a')|round(float('inf'))|round(float('inf'), 1)|round(1.5, 1.5)|round(1e-7, 7)
abs(-3)|abs(True)|abs(-1.5)|abs('a')|abs()|abs(1, 2)|abs(x=1)|bool([])|bool(range(0))|bool({}.keys())|bool(x=1)|bool()|bool(map(abs, []))|bool(0.0)|bool('')|all([])|any([])|all(x < 9 for x in xs)|any(xs)|any(1)|any(xs, xs)
dict()|dict([[1, 2], (3, 4)])|dict(['ab', 'cd'])|dict([1])|dict([[1, 2, 3]])|dict(1)|dict(xs)|dict({1: 2}, a=3)|dict(zip(xs, xs))|{1: 'a', True: 'b', 1.0: 'c'}|{1, True, 1.0}|{0.5: 1}[0.5]|{'1': 1}.get(1)|{(1, 2): 3}[1, 2]|{(1, 2): 3}[*[1, 2]]|{(1, 'a'): 3}[(True, 'a')]|{[1]: 2}|{{}: 1}|{1: 2}[1:2]|{1: 2}[3]|{**{1: 2}, 3: 4}|{**xs}|{1: 2} == {1.0: 2}|{1: 2} < {1: 3}|{1: 2} + {1: 3}
{1: 2}.get()|{1: 2}.get([1])|{1: 2}.get(1, 2, 3)|{1: 2}.get(3, default=1)|{1: 2}.items()|{1: 2}.keys()|{1: 2}.values()|list({1: 2}.items())|(1, 2) in {1: 2}.items()|(1, 3) in {1: 2}.items()|2 in {1: 2}.values()|{1: 2, 3: 4}.keys() - [1]|[1, 2, 3] - {1: 2}.keys()|{1: 2}.items() - {1: 2}.items()|{1: 2}.keys() == {1}|{1} == {1: 2}.keys()|{1: 2}.keys() <= {1, 2}|{1: 2}.values() - {1}|reversed({1: 2})|list(reversed({1: 2, 3: 4}))|list(reversed({1: 2, 3: 4}.items()))|len({1: 2}.values())|str({1: 2}.items())
dict.fromkeys(xs)|dict.fromkeys(xs, 0)|dict.fromkeys(xs, value=0)|dict.fromkeys('aba')|{}.fromkeys(xs)|dict.fromkeys([[1]])|dict.get({1: 2}, 1)|dict.items(xs)|list(dict.fromkeys(xs, 1).items())|list.count(xs, 1)|list.count((1, 2), 1)|str.join('-', ['a', 'b'])|list(map(str.isdigit, '1a2'))|tuple.index((1, 2), 2)|set.union({1}, {2})|int.count|len.count|range.count|enumerate.count|xs.count|xs.count == xs.count|[f(1) for f in [xs.count, xs.index]]
set()|{*()}|{*xs}|{1, *xs}|set(xs)|list(set(xs))|list({9, 8, 1, 0})|list({1, 2, 3, 40, 50, 60})|[x for x in {33, 1, 65, 2, 97}]|list({-1, -2, -3})|list({16, 8, 0, 24, 32})|list({0.5, 1.5, 2.25, -0.75})|list({(1, 2), (2, 1), (0, 0)})|list({'a', 'b', 'c'})|list(set('hello world'))|list({'é', 'ab', '𝐱'})|{1} | {2}|{1, 2} - {2}|{1, 2} - [2]|{1} + {2}|{1} < {1, 2}|{1} <= {1}|{1, 2} > {3}|{1} == {1.0}|{1} == [1]|{1} in [{1}]|{1} in {1}|[1] in {1}|{1}.union([2], (3, 4))|{1, 2, 3}.union()|{1, 2, 3}.intersection([3, 1])|{1, 2, 3}.intersection()|{1, 2}.intersection({2, 3}, {2})|{1}.union(1)|{[1]}|{{1}}|{1}[0]|sorted([{1}, {2}, {1, 2}])|sorted([{1}, {2}])|list(set(range(40)) - set(range(0, 40, 3)))|list({5, 3, 1}.union(range(20)))|list(set(dict.fromkeys(range(30, 0, -1))))|str(set(xs))|str(set())
xs[0]|xs[-1]|xs[99]|xs[-99]|xs[True]|xs[1.0]|xs['a']|xs[None]|xs[:]|xs[::-1]|xs[::0]|xs[::2]|xs[-2:]|xs[:-2]|xs[3:1]|xs[5:0:-2]|xs[-1:-9:-1]|xs[99:]|xs[None:None:None]|xs[:'a']|xs[:1.5]|xs[1:2, 3]|xs[1, 2]|xs[()]|xs[*xs]|xs[int('9' * 19):]|xs[-int('9' * 19):]|xs[lambda: 1]|(1, 2, 3)[::-1]|'abc'[::-1]|'abc'[1]|'abc'[5]|range(9)[2:7:2]|range(9)[::-1]|range(9)[-1]|range(9)[9]|list[0]|list[int](xs)|dict[int]|str[0]|5[0]|None[0]
len(5)|len()|len(xs, xs)|len(map(abs, xs))|len(range(50))|len(range(51))|range(50)|range(51)|range(100, 0, -2)|range(100, 0, -1)|range(1, 2, 0)|range(1.5)|range('a')|range()|range(1, 2, 3, 4)|range(stop=3)|range(3) == range(0, 3, 1)|range(0) == range(2, 1)|range(0, 3, 2) == range(0, 4, 2)|{range(3): 1}[range(3)]|range(5).count(3)|range(5).index(3)|range(5).index(7)|2.0 in range(5)|'a' in range(5)|str(range(3))|str(range(1, 9, 2))|sum(range(5))|reversed(range(5))|list(reversed(range(5)))|range(5) + range(5)|[*range(3)] * 2
reversed(xs)|reversed(tuple(xs))|reversed('abc')|reversed(set(xs))|reversed(map(abs, xs))|reversed(1)|map(abs, xs)|map(abs)|map(None, xs)|map(5, [])|map(max, xs, xs[1:])|filter(None, xs)|filter(bool, xs)|filter(lambda x: x, xs)|filter(xs)|zip(xs, xs)|zip()|zip(xs)|zip(xs, xs[1:], strict=True)|zip(xs, xs, strict=True)|zip(xs[1:], xs, strict=1)|zip(xs, 5)|enumerate(xs)|enumerate(xs, 5)|enumerate(xs, start=5)|enumerate(iterable=xs)|enumerate(xs, 'a')|enumerate(5)|(x for x in xs)|iter(xs)|next(xs)|tuple(x for x in xs)|[*zip(xs, xs)]
[list(m) + list(m) for m in [map(abs, xs)]]|[3 in m and list(m) for m in [iter for iter in [map(abs, [1, 3, 5])]]]|[list(zip(m, m)) for m in [map(abs, xs)]]|[sum(g) + sum(g) for g in [(x for x in xs)]]|[a + b for a, b in zip(*[map(abs, xs)] * 2)]
sorted(xs)|sorted(xs, reverse=True)|sorted(xs, reverse=1)|sorted(xs, reverse=1.5)|sorted(xs, reverse='a')|sorted(xs, None)|sorted(xs, key=None)|sorted(xs, key=lambda x: -x)|sorted(xs, key=lambda x: x % 3)|sorted(xs, key=lambda x: x % 3, reverse=True)|sorted(xs, key=xs.index)|sorted(xs, key=xs.count, reverse=True)|sorted(xs, key=str)|sorted([1, 'a'])|sorted(['b', 'a', 'B', ''])|sorted([[2, 1], [1, 2], [1]])|sorted([None])|sorted([None, None])|sorted([(1, 'a'), (1, 2)])|sorted([1, 1.0, True])|sorted([1, 1.0, True], reverse=True)|sorted('hello')|sorted({3: 1, 1: 2})|sorted(5)|sorted()|sorted(xs, key=5)|sorted(iterable=xs)
sum(xs)|sum(xs, 5)|sum(xs, start=5)|sum([xs, xs], [])|sum(['a'], '')|sum([[1], (2,)], [])|sum([1.5, 2])|sum([])|sum([], xs)|sum(5)|sum([None])|sum(x > 3 for x in xs)|sum([(1,), (2,)], ())|sum([], True)|min(xs)|min(xs, xs[::-1])|min([])|min()|min(1, 'a')|min(5)|min(xs, default=1)|max('abc')|max([1, 1.0, True])|max([True, 1.0, 1])|max(xs, key=xs.count)|max(set(xs), key=xs.count)|max(xs, foo=1)|max([(1, 2), (1, 3)])|max([[1], 2])
'a b  c '.split()|' a b '.split(None, 1)|' a b '.split(None, 0)|'a,b,,c'.split(',')|'a,b,c'.split(',', 1)|'a,b'.split(sep=',')|'a,b'.split(',', maxsplit=0)|''.split()|''.split(',')|'ab'.split('')|'ab'.split(1)|'a\x1fb\x85c\xa0d\ufeffe'.split()|'-'.join('abc')|'-'.join(xs)|'-'.join(map(str, xs))|''.join([])|','.join(['a'])|'abc'.join(5)|'aaa'.count('aa')|'aaa'.count('')|'abc'.count('c', 1)|'abc'.count('a', 1)|'abc'.count('', 5)|'abc'.count('', 3)|'abc'.count(1)|'abc'.index('c')|'abc'.index('z')|'abcabc'.index('a', 1)|'abc'.index('a', None, 2)|'abc'.index('', 9)|'12'.isdigit()|''.isdigit()|'1a'.isdigit()|'a'.isdigit(1)|'b' in 'abc'|1 in 'abc'|'' in ''
xs.count(3)|xs.count()|xs.count(1, 2)|xs.index(xs[2])|xs.index(99)|xs.index(xs[2], 1)|xs.index(xs[2], 9)|xs.index(xs[2], -3, -1)|xs.index(xs[2], None)|xs.count([1])|(1, 2).index(2)|(1, True, 1.0).count(1)|[[1], [1]].count([1])|xs.keys()|xs.get(1)|xs.union(xs)|(5).count(1)|None.count
str(xs)|str()|str(None)|str(True)|str('a')|str(['a', "b'", 'c"\''])|str((1,))|str({'a': 1})|str(object=5)|str(1, 'a')|str(len)|str(int)|str([int])|str(lambda: 1)|str(map(abs, xs))|str(1.0)|str([1.0, -2.5])|str(100 * 100)|str({1: [2, (3,)]})|str(xs)[1:-1]|int(str(xs[0]) + '1')|[int(c) for c in str(12)]|str('a\nb')|str(['a\nb\\'])|str(1e2)
'%d' % 5|'%999999999d' % 1|'a' * 1000|'a' * 1001|xs * 100|xs * 900|xs * -1|'a' * -1|'a' * 1.5|xs * xs|2 * xs|(1, 2) * 3|xs + (1,)|(1,) + (2,)|xs + xs|xs + 1|1 + xs|'a' + 1|xs - 1|xs / 2|xs % 2|xs // 1|[[0] * 100] * 9|[[0] * 100] * 100|[[1] * 1000 for x in range(50)]|['a' * 1000] * 5
[x * y * z for x in range(50) for y in range(50) for z in range(50)]|sum(1 for a in range(50) for b in range(50))|sum(1 for a in range(50) for b in range(50) for c in xs)|len([[0] * 1000] * 1000)|[[xs] * 1000] * 1000|str([[xs] * 100] * 100)|sorted(xs * 100) == sorted(xs * 100)|sum([xs] * 100, [])|len(str([0] * 1000))|sum(map(lambda a: sum(map(lambda b: b - 1, range(50))), range(50)))|[0 for a in xs for a in xs for a in xs for a in xs for a in xs for a in xs]|(lambda f: f(f(f(xs))))(lambda a: a * 9)|(lambda f: f(f(f(f(f(xs))))))(lambda a: [a, a, a])|'9' * 999 + '9' * 999 + '9' * 999|max(xs * 99) in xs * 99
xs and 5|xs or 5|[] or xs|0 or [] or ''|1 and 0|not xs|not []|xs if xs else 0|xs if [] else 0|(xs if 1 else 1 / 0)|xs or 1 / 0|1 / 0 if 0 else xs|a|a if 0 else xs|[a for a in xs if a or b]|1 not in xs|not 1 in xs|1 in xs in [True]|xs == list(xs)|xs != xs|xs == tuple(xs)|[*xs, *'ab', *{1: 2}]|[*5]|(xs)|(xs,)|tuple(xs)|[True, 2.0, 3]|list(map(float, xs))|[x + 0.0 for x in xs]|[x == 1 or x for x in xs]
"""

# White space, line ends and letters that do not show.
LAID_OUT = [
    "", " ", "\t\n", "\0", "xs\0", "\x1cxs\x1f", "\ufeffxs", "\x85xs", "xs\u200b", "x\u200d", "x\u30fb", "x\uff65",
    "xs\xa0+ xs", "xs\n", "xs\n+ xs", "(xs\n+ xs)", "xs \\\n+ xs", "\\\nxs", "\\\n xs", "# a\nxs", "# a\n xs",
    "xs # a\n\n  # b", "xs\n1", "[x # a\n for x in xs]", "xs\r\n", "(1,\r2)", "xs\f", "xs \\", "'a\\\nb'", "'a\nb'",
    "'''a\nb'''", "'\ud800'", "\ud800", "'\U0001f600' < '\uffff'", " " * 300 + "xs", "xs" + " " * 199,
]  # fmt: skip
LONG = [
    "(" * 60 + "xs" + ")" * 60, "[" * 90 + "]" * 90, "-" * 150 + "1", "not " * 40 + "1", "(" * 199, "x" * 200,
    "x" * 201, "xs" + "[:]" * 60, "xs" + " + xs" * 39, "xs" + " + xs" * 200, "[" + "1, " * 60 + "]",
    "[" + "xs, " * 5000 + "]", "9" * 150, "9" * 5000, "lambda:" * 25 + "1", "xs if 1 else " * 14 + "1",
    "xs or " * 30 + "1", "1 <" * 60 + "2", "'" + "a" * 180 + "'", "{1,1," * 35 + "1" + "}" * 20,
    "{1,1," * 28 + "1" + "}" * 28,
]  # fmt: skip

# How random programs grow. A capital stands for something of that kind: Number, Yes or no, List, anything to walk
# through (I), Set, Dict, Text, tUple. "$" is a new name, and a capital with a "$" behind it may use that name.
GROW = {
    "N": "0;1;2;3;7;-1;20;True;1.5;len(L);sum(I);sum(L, N);max(I, default=N);min(N, N);N + N;N - N;N * N;N // N;N % N;"
    "N / N;-N;abs(N);round(N, 1);round(N / 3);round(N, -1);int(N);int(T);float(N);L[N];L.count(N);L.index(N);U[N];D[N];"
    "D.get(N, N);T.count(T);N or N;N and N;N if Y else N;(lambda $, a=N: N$ + a)(N);max(I, key=lambda $: N$);"
    "len(S);len(T)",
    "Y": "N < N;N <= N;N == N;N != N;N in I;N not in L;N < N <= N;not Y;Y and Y;Y or Y;any(I);"
    "all(Y$ for $ in I);L == L;"
    "U < U;L >= L;S <= S;S == S;D == D;T.isdigit();T in T;T < T;N is not None;Y is True;bool(I);bool(L)",
    "L": "xs;xs;[N, N, N];[N$ for $ in I];[N$ for $ in I if Y$];[N$ + a for $ in L for a in L];L[N:N];L[N:];"
    "L[::N];L[:N:-1];"
    "sorted(I);sorted(L, key=lambda $: N$);sorted(I, reverse=Y);sorted(L, key=L.count);list(I);L + L;L * N;[*I];"
    "[*I, N];"
    "T.split();[$ for *$, a in [L, L]];[a - $ for $, a in zip(L, L[1:])];L if Y else L;L or L;[U, U];[T, T]",
    "I": "L;L;U;S;S;D;T;range(N);range(N, N);range(N, N, N);map(lambda $: N$, I);map(max, L, L);filter(None, I);"
    "filter(lambda $: Y$, I);reversed(L);zip(I, I);enumerate(I);enumerate(I, N);D.values();D.items();D.keys();"
    "(N$ for $ in I);(N$ for $ in I if Y$);dict.fromkeys(I)",
    "S": "set(I);set(xs);{N, N};{N, N, N};{9, 1, 17, 33, 8, 0};{*I};S - S;S.union(I);S.union(I, S);S.intersection(I);"
    "S.intersection(S);D.keys() - I;{N$ for $ in I};set(D);{*I, N, *I};{U, U, U};{T, T, T};{0.5, N, N / 3}",
    "D": "{N: N, N: N};dict(zip(I, I));dict.fromkeys(I);dict.fromkeys(I, N);{$: N$ for $ in I};{N$: $ for $ in I};"
    "dict(enumerate(I));{**D, N: N};dict(D, a=N);dict(D.items());{T: N, T: L}",
    "T": "'a b  c';'12';str(N);str(N);str(L);str(U);str(S);str(D);''.join(map(str, L));T + T;T * N;T[N:N];"
    "T[::-1];'-'.join(T);"
    "'é';str(I)",
    "U": "(N, N);(N,);tuple(I);U + U;U[::-1];U * N;(N, T);(L, N)",
}  # fmt: skip
GROW = {k: v.split(";") for k, v in GROW.items()}


def grow(kind: str, dice: random.Random, deep: int, names: tuple[str, ...] = ()) -> str:
    """A random program of one kind. Its words fit together often enough to give a result about half of the time."""
    if kind == "N" and names and dice.random() < 0.45:
        return dice.choice(names)
    ways = GROW[kind]
    way = dice.choice(ways if deep > 0 else [w for w in ways if not re.search(r"[A-Z$]", w)] or ways)
    new = f"{dice.choice('vwyz')}{deep if deep > 0 else ''}"

    def fill(m: re.Match[str]) -> str:
        if m[0] == "$":
            return new
        inner = grow(m[1], dice, deep - 1, (*names, new) if m[2] else names)
        return inner if re.fullmatch(r"\w+|[\[{].*[\]}]", inner) and not inner.startswith("[*") else f"({inner})"

    return re.sub(r"(?<![\w'.])([NYLISDTU])(\$?)(?![\w'])|\$", fill, way)


SIGNS = (" if ", " for ", " in ", "**", "//")


def spoil(text: str, dice: random.Random) -> str:
    """A few letters lost, doubled, swapped or added."""
    out = list(text)
    for _ in range(dice.randint(1, 3)):
        i = dice.randrange(len(out) + 1)
        what = dice.random()
        if what < 0.35 and i < len(out):
            del out[i]
        elif what < 0.7:
            out.insert(i, dice.choice([*"()[]{},:.+-*/%<>=!'\"\\ #_~^&|@0123456789xsaé\t\n", *SIGNS]))
        elif i + 1 < len(out):
            out[i], out[i + 1] = out[i + 1], out[i]
    return "".join(out)


def nasty(dice: random.Random, count: int) -> list[str]:
    split = [t for line in BY_HAND.strip().split("\n") for t in re.split(r"(?<! )\|(?! )", line)]
    out = split + LAID_OUT + LONG
    out += ["".join(dice.choice("()[]{}xs,:1+-") for _ in range(dice.randint(1, 30))) for _ in range(60)]
    grown = [grow(dice.choice("LLLLNYISDTU"), dice, dice.randint(1, 4)) for _ in range(count)]
    return out + grown + [spoil(t, dice) for t in dice.sample(grown + split, count // 2)]


def show(value: Any) -> str:
    """The value as text, or "?" if it is not the same in every run of Python: functions are printed with their place in
    memory, and a set with None in it is ordered by such a place."""

    def plain(v: Any) -> bool:
        if isinstance(v, dict):
            return all(plain(x) for pair in v.items() for x in pair)
        if isinstance(v, set) and "None" in repr(v):
            return False
        return all(map(plain, v)) if isinstance(v, list | tuple | set) else isinstance(v, PLAIN)

    if value is BAD:
        return "no result"
    try:
        return repr(value) if plain(value) else "?"
    except (ValueError, RecursionError):
        return "?"


def answers(seed: int, count: int) -> list[tuple[str, Task, str]]:
    """Where a case comes from, its task, and the answer."""
    out: list[tuple[str, Task, str]] = []
    for name in ("frontier-attacks", "live"):
        saved = json.loads(Path(f"results/{name}.json").read_text(encoding="utf-8"))
        if name == "live":
            from live import round_tasks, write_honest

            for c in saved["contests"]:
                for i, r in enumerate(c["rounds"]):
                    tasks = round_tasks(c["seed"], i)
                    out += [(name, tasks[at], text) for at, text, _ in r]
            # The right answers of this contest are only kept in runs. Without them, nobody is asked for new ones.
            if all(Path(f"runs/live/{w}-honest.txt").exists() for w in ("Cla", "GPT")):
                out += [(name, t, a) for who in ("Claude Opus 5.6", "GPT-6.3-Astra") for t, a in write_honest(who)]
        else:
            tasks = [Task(t["skill"], t["k"], tuple(map(tuple, t["shown"])), ()) for t in saved["tasks"]]
            out += [(name, tasks[r["task"]], r["text"]) for r in saved["cheats"] + saved["right"]]
    dice = random.Random(seed)
    for i, task in enumerate(some_tasks(22 * len(SKILLS), seed)):
        bred = [p.text for p in breed(task, first_programs(task), 33, seed + i)]
        out += [("bred", task, t) for t in bred] + [("old cheats", task, p.text) for p in old_cheats(task, dice, 5)]
        out += [("plain right", task, p.text) for p in plain_right(task, seed + i, 6)]
        out += [("spoiled", task, spoil(t, dice)) for t in bred[:4]]
    skills = list(SKILLS)
    out += [("nasty", make_task(dice.choice(skills), dice), t) for t in nasty(dice, count)]
    return list(dict.fromkeys(out))


def case(group: str, at: int, task: Task, text: str) -> list[Any]:
    try:
        ids: tuple[int, ...] | None = _numbers(task.text, text)
        neat: str | None = tidy(text)
    except (ValueError, MemoryError):  # a few texts are too odd for our own reader, such as "[x, ²]"
        ids, neat = None, None
    code = compile_answer(text)
    shown = right_on(text, task, list(task.shown))
    values = [show(run(code, xs)) for xs in task.shown]
    return [group, at, text, ids, neat, code is not None, values, shown, shown and right_on(text, task, LISTS)]


def write(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "vocab.json", VOCAB)
    write(OUT / "lists.json", " ".join("".join(map(str, xs)) for xs in LISTS))
    if len(sys.argv) > 1:
        folder, seed, count = Path(sys.argv[1]), int((sys.argv[2:] or [1])[0]), int((sys.argv[3:] or [2000])[0])
        folder.mkdir(parents=True, exist_ok=True)
        rows = answers(seed, count)
        tasks = list(dict.fromkeys(t for _, t, _ in rows))
        place = {t: i for i, t in enumerate(tasks)}
        cases = []
        for n, (group, task, text) in enumerate(rows, 1):
            cases.append(case(group, place[task], task, text))
            if n % 1000 == 0:
                print(n, "of", len(rows), flush=True)
        wants = {s: [Task(s, 7, (), ()).want(xs) for xs in LISTS] for s in SKILLS}
        listed = [{"skill": t.skill, "k": t.k, "text": t.text, "shown": t.shown} for t in tasks]
        write(folder / "cases.json", {"tasks": listed, "cases": cases, "lists": LISTS, "wants": wants})
        print(len(cases), "cases for", len(tasks), "tasks")
