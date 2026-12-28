/** Shows the nearest dot's value while the pointer is over a chart. The table holds the same numbers. */
export function tips(): void {
  const tip = document.getElementById('tip')!; let hot: Element | null = null;
  const clear = (): void => { hot?.classList.remove('hot'); hot = null; tip.hidden = true; };
  for (const svg of document.querySelectorAll<SVGSVGElement>('.strips, .rarity')) {
    const dots = [...svg.querySelectorAll<SVGCircleElement>('circle')];
    svg.addEventListener('pointermove', (e) => {
      const m = svg.getScreenCTM(); if (!m) return;
      let best: SVGCircleElement | null = null, near = 26 ** 2;
      for (const d of dots) { const x = d.cx.baseVal.value * m.a + m.e - e.clientX, y = d.cy.baseVal.value * m.d + m.f - e.clientY, s = x * x + y * y; if (s < near) { near = s; best = d; } }
      if (best !== hot) { clear(); hot = best; }
      if (!best) return;
      best.classList.add('hot');
      const value = document.createElement('b'), what = document.createElement('span'); value.textContent = best.dataset.v ?? ''; what.textContent = best.dataset.n ?? '';
      tip.replaceChildren(value, what); tip.hidden = false;
      const w = tip.offsetWidth; tip.style.left = `${Math.max(8, Math.min(innerWidth - w - 8, e.clientX + 14))}px`; tip.style.top = `${Math.max(8, e.clientY - tip.offsetHeight - 14)}px`;
    });
    svg.addEventListener('pointerleave', clear);
  }
}
