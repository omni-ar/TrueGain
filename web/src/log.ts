import { cheatBench } from './page/cheat';
import { recorder } from './page/recorder';
import { tips } from './page/tips';

const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
cheatBench();
tips();

// The run logs are only fetched when the reader gets near them.
const near = new IntersectionObserver((e) => { if (e.some((x) => x.isIntersecting)) { near.disconnect(); void recorder(calm); } }, { rootMargin: '900px' });
near.observe(document.getElementById('recorder')!);
