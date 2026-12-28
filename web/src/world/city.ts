import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { COMMON } from '../engine/glsl';
import type { Frame, Layer, Zone } from '../engine/types';
import { Kit } from './_landairfield';
import { BRIDGES, CITY, type CityPlan, DECK, EDGE, GRID_X, GRID_Z, GROUND, MOUTH, planCity, TURN } from './_landcity';
import { CANOPY, detail, SOFT } from './_landdetail';
import { coastX, FIELD_END, FIELD_SIDE, GAP_GLSL, heightAt, land, RIVER_HALF, RIVER_LINE, useLand } from './_landfield';

const f1 = (x: number): string => x.toFixed(4);

const CITY_GLSL = /* glsl */ `
/** Share of a pixel of width w that falls between a and b of each unit cell. Keeps window grids free of shimmer. */
float band(float x, float w, float a, float b){ w = max(w, 1e-3); float l = x - .5 * w, r = x + .5 * w, k = b - a; return ((floor(r) * k + clamp(fract(r) - a, 0., k)) - (floor(l) * k + clamp(fract(l) - a, 0., k))) / w; }
/** Low sun only reaches what stands above the roofs in front of it. */
float sunAbove(vec3 p){ float n = hash12(floor(p.xz / 70.)); return .42 * smoothstep(70., 190., p.y + 70. * n) * step(0., uSunDir.y); }
const vec3 LAMP = vec3(1., .57, .24), WHITE = vec3(1., .86, .68);
`;

const WALL_VERT = /* glsl */ `
in vec4 aPlace, aSize, aLook; uniform float uRound; out vec3 vW, vN; out vec2 vF; flat out vec4 vLook; flat out vec4 vDim;
void main(){
  float k = mix(1., aSize.w, position.y); vec3 p = vec3(position.x * aSize.x * k, position.y * aSize.y, position.z * aSize.z * k), n = normal; bool top = n.y > .5;
  float wide = uRound > .5 ? 3.14159 * aSize.x : abs(n.x) > .5 ? aSize.z : aSize.x; if (!top) n.y += (1. - aSize.w) * .5 * min(aSize.x, aSize.z) / aSize.y;
  float c = cos(aPlace.w), s = sin(aPlace.w); p.xz = vec2(p.x * c + p.z * s, -p.x * s + p.z * c); n.xz = vec2(n.x * c + n.z * s, -n.x * s + n.z * c);
  vW = aPlace.xyz + p; vN = normalize(n); vF = top ? position.xz * aSize.xz * k : vec2(uv.x * wide, vW.y - ${f1(GROUND)}); vLook = aLook; vDim = vec4(wide, top ? aSize.z * k : aPlace.y - ${f1(GROUND)} + aSize.y, top ? 1. : 0., aSize.y);
  gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.);
}`;

const WALL_FRAG = /* glsl */ `precision highp float; precision highp int; precision highp sampler2DArray;
${COMMON}${CITY_GLSL}
uniform sampler2DArray uDet; in vec3 vW, vN; in vec2 vF; flat in vec4 vLook; flat in vec4 vDim; layout(location = 0) out vec4 o;

/** Light from the rooms behind a patch of windows. Level 0 is single rooms; higher levels are blocks of rooms and drift towards the average. */
vec3 rooms(vec2 cell, float level, float seed, float share, float office){
  float size = exp2(level); vec2 id = floor(cell / size); float h = hash12(id + seed * 517. + level * 31.), g = hash12(id.yx * 1.7 + seed * 91. + 7.);
  float fl = floor(cell.y / size), row = hash12(vec2(fl, seed * 733. + level)), run = hash12(vec2(floor(cell.x / (size * (4. + floor(row * 9.)))), fl + seed * 57.));
  float p = share; if (level < 2.5){ p = row < .2 ? share * .08 : row > .9 ? .92 : share; p = mix(p, run < .45 ? p * .25 : min(1., p * 2.), office); }
  float on = level < .5 ? step(h, p) : mix(p, step(h, p), exp2(-level * 1.1)); on *= mix(1., .55 + .9 * g, exp2(-level * .5)); if (level < .5) on *= g > .94 ? 2.4 : 1.;
  float warm = mix(g, row, office); vec3 tone = warm < .5 ? mix(vec3(1., .5, .2), vec3(1., .66, .36), warm * 2.) : mix(vec3(1., .74, .48), vec3(.78, .9, 1.), (warm - .5) * 2. * mix(.55, 1., office));
  return mix(vec3(1., .72, .45), tone, exp2(-level * .35)) * on; }

void main(){
  vec3 V = normalize(uCamPos - vW), N = normalize(vN); float seed = vLook.x, kind = vLook.y, tint = vLook.w, y = vF.y, dist = length(uCamPos - vW);
  float open = mix(.28, 1., smoothstep(-10., 130., vW.y)), sun = sunAbove(vW), nl = max(dot(N, uSunDir), 0.);
  vec3 amb = mix(uSkyColor, skyRadiance(normalize(N + vec3(0., .5, 0.))), .55), glow = LAMP * 1.15 * exp(-(vW.y - ${f1(GROUND)}) / 13.); vec4 grime = texture(uDet, vec3(vec2(dot(vW.xz, vec2(.7, .71)), vW.y) / 67. + seed, ${SOFT}.));
  vec3 light = uSunColor / TG_PI * nl * sun + amb * open + glow, c;
  if (vDim.z > .5){
    vec2 half_ = .5 * vec2(vDim.x, vDim.y), in_ = half_ - abs(vF); float e = min(in_.x, in_.y), fe = fwidth(e) + .01, rim = smoothstep(.55 + fe, .55 - fe, e), foot = .55 + .45 * smoothstep(.4, 2.6, e);
    vec3 alb = mix(vec3(.05, .05, .055), vec3(.19, .18, .17), hash12(vec2(seed, 3.))) * (.6 + .5 * grime.r + .35 * texture(uDet, vec3(vF / 31. + seed, ${SOFT}.)).g); vec2 cell = vF / 5.2, w2 = fwidth(cell); float unit = step(.86, hash12(floor(cell) + seed * 71.)) * band(cell.x, w2.x, .2, .8) * band(cell.y, w2.y, .25, .7); alb = mix(alb, vec3(.24), unit * .7); alb = mix(alb * foot, vec3(.2, .19, .18), rim);
    if (kind > 3.5 && kind < 4.5) alb *= 1. - .35 * band(vF.x / 7.5, fwidth(vF.x) / 7.5, .42, .58) * step(2., e);
    c = alb * (uSunColor / TG_PI * max(uSunDir.y, 0.) * sun + amb * mix(.5, 1., open) + glow * .8); c += WHITE * .5 * step(.93, hash12(floor(vF / 14.) + seed * 17.)) * exp(-dot(fract(vF / 14.) - .5, fract(vF / 14.) - .5) * 26.) * .5;
    o = vec4(applyAir(c, vW), 1.); return; }

  vec2 fw = vec2(length(vec2(dFdx(vF.x), dFdy(vF.x))), length(vec2(dFdx(y), dFdy(y))));
  float fh = 3.7, bw = 2.4, base = .06, office = 1., metal = 0.; vec4 win = vec4(.2, .8, .2, .82); vec3 wall = vec3(.2), glassTint = vec3(1.);
  if (kind < .5){ fh = 3.95; bw = 1.55 + .5 * fract(seed * 7.); win = vec4(.035, .965, .2, .975); wall = mix(vec3(.05, .055, .06), vec3(.2, .2, .21), step(.6, fract(seed * 11.))); base = mix(.16, .42, fract(seed * 5.)); glassTint = tint < .45 ? vec3(.8, .93, 1.) : tint < .7 ? vec3(.8, .95, .9) : tint < .88 ? vec3(.95) : vec3(1., .82, .62); metal = 1.; }
  else if (kind < 1.5){ fh = 3.8; bw = 2.1 + 1.1 * fract(seed * 7.); win = vec4(.26, .74, .2, .84); wall = mix(vec3(.2, .175, .145), vec3(.31, .29, .26), tint); office = .6; }
  else if (kind < 2.5){ fh = 3.6; bw = 2.7 + 1.4 * fract(seed * 7.); win = vec4(.02, .98, .36, .9); wall = mix(vec3(.15, .15, .155), vec3(.3, .29, .275), tint); office = step(.4, fract(seed * 3.)); }
  else if (kind < 3.5){ fh = 3.35; bw = 2. + 1. * fract(seed * 7.); win = vec4(.29, .71, .26, .8); wall = tint < .5 ? mix(vec3(.135, .092, .075), vec3(.19, .135, .108), tint * 2.) : mix(vec3(.16, .14, .115), vec3(.27, .245, .21), tint * 2. - 1.); office = 0.; }
  else if (kind < 4.5){ fh = 4.8; bw = 5.5; win = vec4(.3, .7, .5, .8); wall = mix(vec3(.13), vec3(.26, .25, .23), tint); office = 0.; }
  else if (kind < 5.5){ fh = 3.9; bw = 4.2; win = vec4(.06, .94, .12, .98); wall = vec3(.2, .195, .185); }
  else { fh = 1.1; bw = 60.; win = vec4(0., 1., .3, .8); wall = mix(vec3(.09), vec3(.2), tint); }
  bw = vDim.x / max(1., floor(vDim.x / bw + .5)); vec2 q = vec2(vF.x / bw, y / fh), w = fw / vec2(bw, fh);
  float street = kind < 4.5 ? step(y, 5.2) : 0.; if (street > .5){ q.y = y / 5.2; w.y = fw.y / 5.2; win = vec4(.06, .94, .08, .7); }
  float gx = band(q.x, w.x, win.x, win.y), gy = band(q.y, w.y, win.z, win.w), g = gx * gy;
  float crown = step(vDim.y - 1.4, y) * step(kind, 4.5) * step(12., vDim.w); g *= 1. - crown;                     // parapet
  float near = 1. - smoothstep(.25, .8, max(w.x, w.y)), level = max(log2(max(w.x, w.y) * 1.5), 0.), l0 = floor(level);

  // Wall between the windows: piers stand proud and catch light on one side, sills keep a line of shade.
  wall *= .72 + .5 * grime.r + .15 * (grime.g - .5); float side = band(q.x, w.x, win.y, min(win.y + .07, 1.)), under = band(q.y, w.y, max(win.z - .1, 0.), win.z); wall *= 1. - .4 * side - .3 * under * near;
  if (kind > .5 && kind < 1.5){ float big = band(q.x / 4., w.x / 4., 0., .08); wall *= 1. + .25 * big; g *= 1. - big; }
  vec3 solid = wall * light; if (metal > .5) solid += .05 * skyRadiance(reflect(-V, N)) * open;

  if (kind > 4.5 && kind < 5.5){ float lampAt = step(.9, hash12(floor(q) + seed * 99.)) * vLook.z * 3.; vec3 hole = vec3(.016) * light * 4. + WHITE * lampAt * (.25 + .9 * exp(-dot(fract(q) - .6, fract(q) - .6) * 9.)) * mix(1., .4, smoothstep(.3, 1., w.x)); c = mix(solid, hole, g); }
  else if (kind > 6.5 && vLook.z > .5){ float fin = band(vF.x / 1.6, fw.x / 1.6, .25, .85); c = solid + mix(vec3(1., .72, .42), vec3(.86, .93, 1.), step(.55, tint)) * fin * mix(.25, 1.1, smoothstep(0., vDim.w, vDim.y - y)); }
  else if (kind > 5.5){ c = solid * mix(1., .55, g); }
  else {
    float share = mix(vLook.z, .74, street);
    vec3 room = mix(rooms(q, l0, seed, share, office), rooms(q, l0 + 1., seed, share, office), level - l0);
    vec2 in01 = clamp((fract(q) - win.xz) / (win.yw - win.xz), 0., 1.); float h2 = hash12(floor(q) + seed * 211.), blind = step(1. - in01.y, h2 * h2 * .9) * step(.35, h2);
    float inside = mix(.62, 1.25, in01.y) * mix(1., .38, blind) * (1. - .45 * step(in01.y, .32) * step(.5, hash12(floor(vec2(q.x * 3.5, q.y)) + seed)));
    room *= mix(.9, inside, near) * mix(mix(1.7, 1.15, office), 2.4, street);
    // Panes are never quite flat, so each one mirrors a slightly different bit of sky or of the building across the street.
    vec2 j = hash22(floor(q * vec2(1., 1.)) + seed * 77.) - .5; vec3 T = normalize(vec3(N.z, 0., -N.x)), nn = normalize(N + (T * j.x + vec3(0., 1., 0.) * j.y) * .022 * mix(.25, 1., near)); vec3 R = reflect(-V, nn);
    float over = (mix(20., 105., hash12(floor(vec2(atan(R.x, R.z) * 9., seed * 13.)))) - vW.y) / 260., hid = smoothstep(over + .035, over - .035, R.y);
    float cosv = max(dot(N, V), 0.), F = base + (1. - base) * pow(clamp(1. - cosv, 0., 1.), 5.); vec3 across = (amb * .1 + glow * .2 + vec3(1., .7, .42) * .12 * hash12(floor(vec2(atan(R.x, R.z) * 60., R.y * 80.)))) * 1.;
    vec3 mirror = mix(skyRadiance(R), across, hid) * glassTint + uSunColor * sun * (1. - hid) * pow(max(dot(R, uSunDir), 0.), 700.) * 9.;
    vec3 pane = mirror * F + room * (1. - F) + vec3(.012, .014, .016) * light; if (metal > .5) solid = mix(solid, mirror * F * .8 + wall * light * .4, .6);
    c = mix(solid, pane, g);
  }
  o = vec4(applyAir(c, vW), 1.);
}`;

const GROUND_FRAG = /* glsl */ `precision highp float; precision highp int; precision highp sampler2DArray;
${COMMON}${CITY_GLSL}${GAP_GLSL}
uniform sampler2DArray uDet; in vec3 vW; layout(location = 0) out vec4 o;
const float GX = ${f1(GRID_X)}, GZ = ${f1(GRID_Z)}, E0 = ${f1(EDGE)}; const vec4 TN = vec4(${f1(TURN.x)}, ${f1(TURN.z)}, ${f1(Math.cos(TURN.a))}, ${f1(Math.sin(TURN.a))});
float wideX(float i){ return mod(i, 4.) < .5 ? 15. : 9.; } float wideZ(float i){ return mod(i, 5.) < .5 ? 13. : 7.; }
/** Light under a row of lamps standing every s metres, off metres from us. */
vec3 pool(float along, float off, float s, float w){ float a = (fract(along / s) - .5) * s, d = a * a + off * off; return LAMP * mix(1. / (1. + d / 42.) / (1. + d / 42.), .16 / (1. + off * off / 60.), clamp(w / s * 1.6, 0., 1.)); }
void main(){
  vec2 p = vW.xz; float gap = riverGap(p); if (gap < .3 || (abs(p.x) < ${f1(FIELD_SIDE)} && p.y > ${f1(FIELD_END)})) discard; bool turned = p.x < TN.x; vec2 q = p; if (turned){ vec2 d = p - TN.xy; q = vec2(d.x * TN.z - d.y * TN.w, d.x * TN.w + d.y * TN.z); }
  vec2 fw = vec2(length(vec2(dFdx(q.x), dFdy(q.x))), length(vec2(dFdx(q.y), dFdy(q.y)))); float dist = length(uCamPos - vW);
  vec4 a = texture(uDet, vec3(p / 97., ${SOFT}.)), b = texture(uDet, vec3(p / 13., ${SOFT}.)); vec3 alb, em = vec3(0.), lamp = vec3(0.); float wet = 0.;
  vec2 g = vec2((q.x - E0) / GX, q.y / GZ), id = floor(g + .5), off = (g - id) * vec2(GX, GZ), wide = vec2(wideX(id.x), wideZ(id.y)); bool park = gap < 15.;
  vec3 tar = vec3(.032, .033, .036) * (.7 + .6 * a.r) * (.8 + .4 * b.g), slab = vec3(.13, .125, .118) * (.75 + .5 * a.g) * (.85 + .3 * b.r);
  if (park){
    // The walk along the river: paving, planters and a low wall.
    alb = slab * (.8 + .4 * step(.5, fract(gap / 3.))) ; alb = mix(alb, vec3(.03, .04, .02) * (.6 + .8 * b.b), step(8., gap) * step(gap, 12.)); float s_ = abs(p.x) < 200. ? p.y + 4500. : p.x + p.y; lamp = pool(s_, gap - 4., 27., fw.y) * .9;
  } else {
    float rx = smoothstep(wide.x + fw.x * .5, wide.x - fw.x * .5, abs(off.x)), rz = smoothstep(wide.y + fw.y * .5, wide.y - fw.y * .5, abs(off.y)), road = max(rx, rz);
    vec4 crown = texture(uDet, vec3(p / 150., ${CANOPY}.)); vec3 yard = mix(slab * .5, mix(vec3(.034, .04, .022), vec3(.014, .02, .009) * (.4 + 1.1 * crown.a), smoothstep(.22, .34, crown.b + .25 * (a.b - .5))), step(.35, hash12(floor(g) + 5.))); float kerb = max(smoothstep(wide.x + 5., wide.x + 4., abs(off.x)), smoothstep(wide.y + 5., wide.y + 4., abs(off.y))); alb = mix(mix(yard, slab, kerb), tar, road); wet = road;
    float mark = rx * (1. - rz) * band(abs(off.x) / 3.4, fw.x / 3.4, .46, .54) * band(q.y / 10., fw.y / 10., 0., .35) + rz * (1. - rx) * band(abs(off.y) / 3.4, fw.y / 3.4, .46, .54) * band(q.x / 10., fw.x / 10., 0., .35); alb = mix(alb, vec3(.4), mark * .7);
    vec4 part = texture(uDet, vec3(p / 5300. + .2, ${SOFT}.)); lamp = pool(q.y - ${f1(CITY.z1)}, abs(off.x) - wide.x + 1., 36., fw.y) * (wide.x > 10. ? 1. : .6) + pool(q.x, abs(off.y) - wide.y + 1., 40., fw.x) * (wide.y > 10. ? .8 : .4); lamp *= mix(.22, 1.05, smoothstep(.34, .66, part.r)) * (turned ? .55 : 1.); lamp = mix(lamp, dot(lamp, vec3(.4)) * WHITE, step(.56, part.g));   // some quarters are darker, some already have white lamps
    lamp += WHITE * .16 * kerb * (1. - road);
  }
  float fade = smoothstep(${f1(CITY.z1 + 260)}, ${f1(CITY.z1 - 60)}, p.y); lamp *= fade; alb = mix(vec3(.03, .034, .02) * (.7 + .6 * a.r), alb, fade);
  vec3 V = normalize(uCamPos - vW), light = uSkyColor * mix(.4, .9, park ? 1. : 0.) + lamp * 9.; vec3 c = alb * light; float F = .02 + .98 * pow(clamp(1. - V.y, 0., 1.), 5.); c += wet * F * skyRadiance(reflect(-V, vec3(0., 1., 0.))) * (park ? .5 : .12) * (.6 + .5 * a.a);
  o = vec4(applyAir(c, vW), 1.);
}`;

/** Small lights drawn as soft dots that never get thinner than a pixel or two; they dim instead. */
const DOT_FRAG = /* glsl */ `precision highp float; in vec3 vC; layout(location = 0) out vec4 o; void main(){ vec2 d = gl_PointCoord * 2. - 1.; float r = dot(d, d); if (r > 1.) discard; float k = 1. - r; o = vec4(vC * k * k, 1.); }`;
const DOT = /* glsl */ `${COMMON}
out vec3 vC; void dotAt(vec3 p, float wide, vec3 c){ gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.); float px = wide * projectionMatrix[1][1] * .5 * uResolution.y / max(gl_Position.w, 1.), size = clamp(px * 2.2, 2.6, 42.); vec4 a = airlight(p); vC = c * a.a * min(1., px * px * 4.84 / (size * size)); gl_PointSize = size; gl_Position.z -= .4 * gl_Position.w / max(gl_Position.w, 40.); }
`;
const LAMP_VERT = `${DOT} in vec4 aLamp; void main(){ float h = hash12(aLamp.xz); vec3 c = aLamp.w < .5 ? mix(vec3(1., .5, .17), vec3(1., .62, .3), h) : aLamp.w < 1.5 ? mix(vec3(1., .84, .62), vec3(.85, .93, 1.), h) : mix(vec3(1., .55, .22), vec3(1., .8, .55), h); float tw = aLamp.w > 1.5 ? .8 + .2 * sin(uTime * (2. + 3. * h) + h * 50.) : 1.; dotAt(aLamp.xyz, aLamp.w > 1.5 ? 1.5 : .95, c * (aLamp.w > 1.5 ? 16. : 22. + 34. * h * h) * tw); }`;
const CAR_VERT = `${DOT} in vec4 aLane; in vec3 aCar; void main(){
  float dir = sign(aLane.w), v = 11. + 7. * aCar.y, s = fract(aCar.x + dir * uTime * v / aLane.z) * aLane.z + aLane.y; bool alongX = abs(aLane.w) > 1.5; vec3 p = alongX ? vec3(s, aCar.z + .7, aLane.x) : vec3(aLane.x, aCar.z + .7, s);
  vec3 to = normalize(uCamPos - p), fwd = alongX ? vec3(dir, 0., 0.) : vec3(0., 0., dir); float f = dot(to, fwd); vec3 c = f > 0. ? mix(vec3(1., .8, .55), vec3(.85, .93, 1.), step(.45, aCar.y)) * (9. + 90. * pow(f, 6.)) : vec3(1., .035, .012) * (9. + 16. * -f); dotAt(p, .62, c); }`;
const BEACON_VERT = `${DOT} in vec4 aLamp; void main(){ float t = fract(uTime / 2.6 + aLamp.w), on = aLamp.w < .3 ? 1. : smoothstep(0., .12, t) * smoothstep(.62, .42, t); dotAt(aLamp.xyz, 1.1, vec3(1., .045, .02) * (4. + 60. * on)); }`;

const CRANE_VERT = /* glsl */ `in vec4 aPlace; in vec2 aLift; in float aPart; out vec3 vW, vN; out vec2 vF; void main(){ vec3 p = position; if (aPart < .5) p.y *= aLift.x; else { p.x *= aPart < 1.5 ? aLift.y : aLift.y * .32; p.y += aLift.x; } vF = aPart < .5 ? vec2(uv.x * 2., p.y) : vec2(p.x, uv.y * 1.6); float a = aPart < .5 ? 0. : aPlace.w, c = cos(a), s = sin(a); p.xz = vec2(p.x * c + p.z * s, -p.x * s + p.z * c); vN = vec3(normal.x * c + normal.z * s, normal.y, -normal.x * s + normal.z * c); vW = aPlace.xyz + p; gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.); }`;
const CRANE_FRAG = /* glsl */ `precision highp float; ${COMMON} in vec3 vW, vN; in vec2 vF; uniform float uSoft; layout(location = 0) out vec4 o; void main(){ vec2 q = vF / 2.; if (vF.x > 2.5 || vF.y <= 1.7) q = vec2(vF.y / 1.6, vF.x / 1.6); q.y = fract(q.y); float w = fwidth(q.x) + fwidth(vF.y / 2.), d = min(min(q.x, 1. - q.x), abs(q.x - (q.y < .5 ? q.y * 2. : 2. - q.y * 2.)) * .7); float a = mix(smoothstep(.1 + w * .5, .1 - w * .5, d), .42, clamp(w * 1.4 - .2, 0., 1.)); if (a < mix(.38, .05, uSoft)) discard;
  vec3 c = vec3(.34, .2, .05) * (uSunColor / TG_PI * max(dot(normalize(vN), uSunDir), 0.) * smoothstep(60., 180., vW.y) + mix(uSkyColor, skyRadiance(normalize(vN + vec3(0., .4, 0.))), .5)); o = vec4(applyAir(c, vW), a); }`;

class City implements Layer {
  readonly name = 'city'; readonly stage = 'opaque' as const; readonly zones: readonly Zone[] = ['city']; readonly object = new THREE.Group();
  private ready = false; private walls!: THREE.ShaderMaterial; private readonly dots: THREE.Points[] = [];
  private readonly sorted: { attr: THREE.InstancedBufferAttribute[]; geo: THREE.InstancedBufferGeometry; all: Float32Array; cells: { x: number; z: number; r: number; h: number; at: number; n: number; d: number }[]; last: string }[] = [];
  private readonly frustum = new THREE.Frustum(); private readonly ball = new THREE.Sphere(); private readonly m = new THREE.Matrix4();

  constructor(private readonly engine: Engine) {}

  async init(f: Frame): Promise<void> {
    await useLand(f); const sh = { ...this.engine.shared, uDet: { value: detail(f.renderer) } };
    this.walls = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: WALL_VERT, fragmentShader: WALL_FRAG, uniforms: { ...sh, uRound: { value: 0 } }, toneMapped: false });
    const cam = new THREE.Camera(), scene = new THREE.Scene(), probe = (m: THREE.Material): void => { scene.add(new THREE.Mesh(new THREE.PlaneGeometry(), m)); };
    this.floor = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: 'out vec3 vW; void main(){ vW = position; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.); }', fragmentShader: GROUND_FRAG, uniforms: sh, toneMapped: false });
    this.steel = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: CRANE_VERT, fragmentShader: CRANE_FRAG, uniforms: { ...this.engine.shared, uSoft: { value: 1 } }, toneMapped: false, side: THREE.DoubleSide });
    probe(this.walls); probe(this.floor); probe(this.steel); for (const v of [LAMP_VERT, CAR_VERT, BEACON_VERT]) probe(this.glow(v)); await f.renderer.compileAsync(scene, cam);
  }
  private floor!: THREE.ShaderMaterial; private steel!: THREE.ShaderMaterial;

  private static boxGeometry(): THREE.BufferGeometry {
    const g = new THREE.BoxGeometry(1, 1, 1); g.translate(0, 0.5, 0); const ix = [...g.getIndex()!.array]; ix.splice(18, 6); g.setIndex(ix); return g;      // no underside
  }
  private static roundGeometry(): THREE.BufferGeometry { const g = new THREE.CylinderGeometry(0.5, 0.5, 1, 28, 1); g.translate(0, 0.5, 0); return g; }

  /** Buildings are grouped into squares so that only those in view are sent, nearest first. */
  private crowd(base: THREE.BufferGeometry, data: Float32Array, mat: THREE.Material): void {
    const n = data.length / 12, geo = new THREE.InstancedBufferGeometry(); for (const k of ['position', 'normal', 'uv']) geo.setAttribute(k, base.getAttribute(k)); geo.setIndex(base.getIndex());
    const map = new Map<string, number[]>(); for (let i = 0; i < n; i++) { const k = `${Math.floor(data[i * 12]! / 420)},${Math.floor(data[i * 12 + 2]! / 420)}`; let a = map.get(k); if (!a) map.set(k, (a = [])); a.push(i); }
    const all = new Float32Array(data.length), cells: (typeof this.sorted)[number]['cells'] = []; let at = 0;
    for (const [k, list] of map) { const [x, z] = k.split(',').map(Number) as [number, number]; let h = 0; const from = at; for (const i of list) { all.set(data.subarray(i * 12, i * 12 + 12), at * 12); at++; h = Math.max(h, data[i * 12 + 1]! + data[i * 12 + 5]!); } cells.push({ x: (x + 0.5) * 420, z: (z + 0.5) * 420, r: 345, h, at: from, n: list.length, d: 0 }); }
    const buf = new THREE.InstancedInterleavedBuffer(new Float32Array(data.length), 12); buf.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('aPlace', new THREE.InterleavedBufferAttribute(buf, 4, 0)); geo.setAttribute('aSize', new THREE.InterleavedBufferAttribute(buf, 4, 4)); geo.setAttribute('aLook', new THREE.InterleavedBufferAttribute(buf, 4, 8)); geo.instanceCount = 0;
    const mesh = new THREE.Mesh(geo, mat); mesh.frustumCulled = false; this.object.add(mesh); this.sorted.push({ attr: [buf as unknown as THREE.InstancedBufferAttribute], geo, all, cells, last: '' });
  }

  private readonly glows = new Map<string, THREE.ShaderMaterial>();
  private glow(vertex: string): THREE.ShaderMaterial {
    let m = this.glows.get(vertex); if (!m) this.glows.set(vertex, (m = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: vertex, fragmentShader: DOT_FRAG, uniforms: this.engine.shared as unknown as Record<string, THREE.IUniform>, transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, toneMapped: false })));
    return m;
  }

  private points(vertex: string, attrs: Record<string, [Float32Array, number]>, n: number): void {
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3)); for (const [k, [a, s]] of Object.entries(attrs)) g.setAttribute(k, new THREE.BufferAttribute(a, s));
    const p = new THREE.Points(g, this.glow(vertex));
    p.frustumCulled = false; this.dots.push(p); this.object.add(p);
  }

  private build(): void {
    this.ready = true; const plan: CityPlan = planCity(coastX, (x, z) => heightAt('city', x, z));
    this.crowd(City.boxGeometry(), plan.boxes, this.walls); const round = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: WALL_VERT, fragmentShader: WALL_FRAG, toneMapped: false }); round.uniforms = { ...this.walls.uniforms, uRound: { value: 1 } }; this.crowd(City.roundGeometry(), plan.rounds, round);
    // Streets, cut along the shoreline, with a quay wall down into the water.
    const v: number[] = [], ix: number[] = [], rows = 220, cols = 16, zA = CITY.z1 + 340, zB = CITY.z0 - 900;
    for (let j = 0; j <= rows; j++) { const z = zA + ((zB - zA) * j) / rows, e = coastX(z); for (let i = 0; i <= cols; i++) v.push(CITY.x0 - 700 + ((e - CITY.x0 + 700) * i) / cols, GROUND, z); v.push(e, GROUND + 0.9, z, e + 0.8, GROUND + 0.9, z, e + 1, -5, z); }
    const n = cols + 4; for (let j = 0; j < rows; j++) for (let i = 0; i < n - 1; i++) { const a = j * n + i, b = a + 1, c = a + n, d = c + 1; ix.push(a, b, c, b, d, c); }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); g.setIndex(ix); const floor = new THREE.Mesh(g, this.floor); floor.frustumCulled = false; floor.renderOrder = 2; this.object.add(floor);
    // Cranes: a mast, a long arm and a short one with its weight.
    const parts: [THREE.BufferGeometry, number][] = [[new THREE.BoxGeometry(2, 1, 2).translate(0, 0.5, 0), 0], [new THREE.BoxGeometry(1, 1.6, 1.4).translate(0.5, 0.5, 0), 1], [new THREE.BoxGeometry(1, 1.4, 1.4).translate(-0.5, 0.5, 0), 2], [new THREE.BoxGeometry(0.12, 4, 2).translate(-0.95, -1, 0), 2]];
    const P: number[] = [], N: number[] = [], U: number[] = [], A: number[] = [], I: number[] = []; for (const [b, k] of parts) { const o = P.length / 3; P.push(...b.getAttribute('position').array); N.push(...b.getAttribute('normal').array); U.push(...b.getAttribute('uv').array); for (let i = 0; i < b.getAttribute('position').count; i++) A.push(k); for (const i of b.getIndex()!.array) I.push(i + o); }
    const cg = new THREE.InstancedBufferGeometry(); cg.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); cg.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); cg.setAttribute('uv', new THREE.Float32BufferAttribute(U, 2)); cg.setAttribute('aPart', new THREE.Float32BufferAttribute(A, 1)); cg.setIndex(I);
    const cn = plan.cranes.length / 6, place = new Float32Array(cn * 4), lift = new Float32Array(cn * 2); for (let i = 0; i < cn; i++) { place.set(plan.cranes.subarray(i * 6, i * 6 + 4), i * 4); lift.set(plan.cranes.subarray(i * 6 + 4, i * 6 + 6), i * 2); }
    cg.setAttribute('aPlace', new THREE.InstancedBufferAttribute(place, 4)); cg.setAttribute('aLift', new THREE.InstancedBufferAttribute(lift, 2)); cg.instanceCount = cn; const cranes = new THREE.Mesh(cg, this.steel); cranes.frustumCulled = false; this.object.add(cranes);
    this.points(LAMP_VERT, { aLamp: [plan.lamps, 4] }, plan.lamps.length / 4); this.points(BEACON_VERT, { aLamp: [plan.beacons, 4] }, plan.beacons.length / 4);
    const c = plan.cars.length / 7, la = new Float32Array(c * 4), ca = new Float32Array(c * 3); for (let i = 0; i < c; i++) { la.set(plan.cars.subarray(i * 7, i * 7 + 4), i * 4); ca.set(plan.cars.subarray(i * 7 + 4, i * 7 + 7), i * 3); } this.points(CAR_VERT, { aLane: [la, 4], aCar: [ca, 3] }, c);
    this.waterside();
  }

  /** River walls and bridges. */
  private waterside(): void {
    const kit = new Kit(-1), line = RIVER_LINE.map(([x, z]) => new THREE.Vector2(x, z));
    for (const e of [-1, 1]) {
      const pts = line.map((p, i) => { const a = line[Math.max(0, i - 1)]!, b = line[Math.min(line.length - 1, i + 1)]!, d = b.clone().sub(a).normalize(); return p.clone().add(new THREE.Vector2(d.y, -d.x).multiplyScalar(e * RIVER_HALF)); });
      for (let i = 0; i + 1 < pts.length; i++) {
        const a = pts[i]!, b = pts[i + 1]!, n = Math.max(1, Math.round(a.distanceTo(b) / 600)), out = b.clone().sub(a).normalize(), o = new THREE.Vector2(out.y, -out.x).multiplyScalar(e * 0.9);
        for (let k = 0; k < n; k++) { const p = a.clone().lerp(b, k / n), q = a.clone().lerp(b, (k + 1) / n), t = GROUND + 1; if (p.x > 905 && q.x > 905) continue; const L = [p.x, p.y], R = [q.x, q.y]; kit.face([L[0]!, -6, L[1]!], [R[0]!, -6, R[1]!], [L[0]!, t, L[1]!], [R[0]!, t, R[1]!], 3, 0.4); kit.face([L[0]!, t, L[1]!], [R[0]!, t, R[1]!], [L[0]! + o.x, t, L[1]! + o.y], [R[0]! + o.x, t, R[1]! + o.y], 3, 0.6); kit.face([L[0]! + o.x, GROUND - 1, L[1]! + o.y], [R[0]! + o.x, GROUND - 1, R[1]! + o.y], [L[0]! + o.x, t, L[1]! + o.y], [R[0]! + o.x, t, R[1]! + o.y], 3, 0.5); }
      }
    }
    /** A concrete bridge whose girders deepen over each pier. at: along the span and across it to world x, z. */
    const bridge = (at: (s: number, w: number) => [number, number], from: number, to: number, spans: number, half: number): void => {
      const n = spans * 10, low = (i: number): number => { const t = ((i / n) * spans) % 1, k = 2 * Math.abs(t - 0.5); return DECK - 1.7 - 5.2 * k * k * k; }, v = (s: number, w: number, y: number): number[] => { const [x, z] = at(s, w); return [x, y, z]; };
      for (let i = 0; i < n; i++) {
        const a = from + ((to - from) * i) / n, b = from + ((to - from) * (i + 1)) / n, ya = low(i), yb = low(i + 1);
        for (const w of [-half, half]) { kit.face(v(a, w, ya), v(b, w, yb), v(a, w, DECK + 1), v(b, w, DECK + 1), 3, 0.7); kit.face(v(a, w * 0.965, DECK), v(b, w * 0.965, DECK), v(a, w * 0.965, DECK + 1), v(b, w * 0.965, DECK + 1), 3, 0.7); }
        kit.face(v(a, -half, ya), v(b, -half, yb), v(a, half, ya), v(b, half, yb), 3, 0.2); kit.face(v(a, -half, DECK), v(b, -half, DECK), v(a, half, DECK), v(b, half, DECK), 7, 0.2);
      }
      for (let i = 1; i < spans; i++) { const s = from + ((to - from) * i) / spans, [x0, z0] = at(s - 2.2, -half * 0.86), [x1, z1] = at(s + 2.2, half * 0.86); kit.box(Math.min(x0, x1), -8, Math.min(z0, z1), Math.max(x0, x1), DECK - 6.4, Math.max(z0, z1), 3); }
    };
    for (const z of BRIDGES) { bridge((s, w) => [s, z + w], -166, 166, 5, 11.5); for (const e of [-1, 1]) for (let k = 0; k < 6; k++) kit.face([e * (166 + k * 13), DECK - k * 1.25, z - 11], [e * (166 + k * 13), DECK - k * 1.25, z + 11], [e * (179 + k * 13), DECK - (k + 1) * 1.25, z - 11], [e * (179 + k * 13), DECK - (k + 1) * 1.25, z + 11], 7, 0.3); }
    bridge((s, w) => [MOUTH + w, s], -3410, -2750, 7, 11.5);
    // A wall round the airfield, where the streets end.
    const F = FIELD_SIDE, E = FIELD_END, top = GROUND + 1.6, run = (a: number[], b: number[]): void => { const n = Math.ceil(Math.hypot(b[0]! - a[0]!, b[1]! - a[1]!) / 400); for (let i = 0; i < n; i++) { const p = [0, 1].map((k) => a[k]! + ((b[k]! - a[k]!) * i) / n), q = [0, 1].map((k) => a[k]! + ((b[k]! - a[k]!) * (i + 1)) / n); kit.face([p[0]!, -1.5, p[1]!], [q[0]!, -1.5, q[1]!], [p[0]!, top, p[1]!], [q[0]!, top, q[1]!], 3, 0.45); } };
    run([-F, CITY.z1 + 340], [-F, E]); run([-F, E], [F, E]); run([F, E], [F, CITY.z1 + 340]);
    this.stone = kit.build(this.engine.shared, this.engine.renderer); this.stone.uniforms.uNight!.value = 1; this.stone.object.frustumCulled = false; this.object.add(this.stone.object);
  }
  private stone!: ReturnType<Kit['build']>;
  /** Lays the city out ahead of time. Its ground must be ready. */
  prepare(): void { if (!this.ready) this.build(); }

  update(f: Frame): void {
    this.prepare(); this.steel.alphaToCoverage = f.quality.msaa > 0; this.steel.uniforms.uSoft!.value = f.quality.msaa > 0 ? 1 : 0;
    this.stone.uniforms.uCNear!.value = land('city').cover[1];
    const c = f.camera.position; this.frustum.setFromProjectionMatrix(this.m.multiplyMatrices(f.camera.projectionMatrix, f.camera.matrixWorldInverse));
    for (const s of this.sorted) {
      const seen = s.cells.filter((q) => { q.d = Math.hypot(q.x - c.x, q.z - c.z); this.ball.center.set(q.x, q.h / 2, q.z); this.ball.radius = Math.hypot(q.r, q.h / 2); return this.frustum.intersectsSphere(this.ball); }).sort((a, b) => a.d - b.d);
      const key = seen.map((q) => q.at).join(); if (key === s.last) continue; s.last = key;
      const buf = s.attr[0] as unknown as THREE.InstancedInterleavedBuffer, a = buf.array as Float32Array; let k = 0; for (const q of seen) { a.set(s.all.subarray(q.at * 12, (q.at + q.n) * 12), k * 12); k += q.n; }
      buf.clearUpdateRanges(); buf.addUpdateRange(0, k * 12); buf.needsUpdate = true; s.geo.instanceCount = k;
    }
  }
}

let live: City | undefined;
export const create = (engine: Engine): Layer => (live = new City(engine));
/** Used by _landready.ts. */
export const prepareCity = (): void => live?.prepare();
