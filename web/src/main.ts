import { contest } from './page/contest';
import { film } from './page/film';
import { marks, type MarksData } from './page/marks';
import { scope, type ScopeData } from './page/scope';

const calm = matchMedia('(prefers-reduced-motion: reduce)').matches, data = <T>(id: string): T => JSON.parse(document.getElementById(id)!.textContent!) as T;
scope(data<ScopeData>('scope-data'), calm);
marks(data<MarksData>('marks-data'), calm);
contest(data('contest-data'), calm);
void film(calm);
// The cockpit brings a small Python reader with it, so it comes after everything that is seen first.
void import('./page/range').then((m) => m.range(calm));
