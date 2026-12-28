import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { COMMON } from '../engine/glsl';
import type { Frame, Layer, Zone } from '../engine/types';
import { APRON } from './_landairfield';
import { detail, MEADOW, SCREE, SOFT } from './_landdetail';
import { land, LAND_ZONES, NOISE, RIVER_GLSL, RIVER_HALF, RIVER_LINE, RIVER_Y, useLand } from './_landfield';
import { MIRROR } from './_landwater';

/** The film's runway: along minus z from START to END, HALF metres to each side, top at y = 0. */
const START = 200, END = -2600, HALF = 22.5, SIDE = 215, TAXI = 110;

const FIELD = /* glsl */ `
const float Z0 = ${START.toFixed(1)}, Z1 = ${END.toFixed(1)}, HALF = ${HALF.toFixed(1)}, TAXI = ${TAXI.toFixed(1)};
/** Distance to the edge of anything paved, positive inside. */
float paved(vec2 p){
  float run = min(HALF + 7.5 - abs(p.x), min(Z0 + 60. - p.y, p.y - Z1 + 60.)), taxi = min(11.5 - abs(p.x - TAXI), min(-40. - p.y, p.y + 2200.));
  float link = min(min(p.x - 20., TAXI - p.x), 11.5 - min(min(abs(p.y + 60.), abs(p.y + 1000.)), min(abs(p.y + 1720.), abs(p.y + 2180.))));
  float apron = min(min(p.x - ${APRON.x0.toFixed(1)}, ${APRON.x1.toFixed(1)} - p.x), min(p.y - ${APRON.z0.toFixed(1)}, ${APRON.z1.toFixed(1)} - p.y)), way = min(min(p.x - TAXI, ${APRON.x0.toFixed(1)} + 2. - p.x), 12. - min(abs(p.y + 640.), abs(p.y + 1300.)));
  return max(max(run, taxi), max(link, max(apron, way))); }
/** The same colours and patches as the open ground around the field, so that no edge shows. */
vec3 turf(int zone, float dry){ return zone == 0 ? mix(vec3(.066, .078, .032), vec3(.2, .165, .085), dry) : zone == 1 ? mix(vec3(.05, .078, .022), vec3(.2, .155, .06), dry) : mix(vec3(.052, .07, .028), vec3(.15, .13, .066), dry); }
float dryness(int zone, vec4 low, vec4 mid, vec4 big){ vec4 l = (low - .5) * 2., m = (mid - .5) * 2.; return clamp(zone == 0 ? .52 + .5 * m.w + .35 * l.y : zone == 1 ? .45 + .6 * m.w + .35 * l.y + .8 * (big.x - .5) : .5 + .6 * m.w + .4 * l.y, 0., 1.); }
const mat2 T1 = mat2(.8, .6, -.6, .8), T2 = mat2(.28, .96, -.96, .28);
`;

const FLOOR_FRAG = /* glsl */ `precision highp float; precision highp int; precision highp sampler2DArray; precision highp sampler2DShadow;
${COMMON}${MIRROR}${FIELD}
uniform sampler2DArray uDet; uniform sampler2D uCNear; uniform sampler2DShadow uShadow; uniform mat4 uShadowM; uniform float uHasShadow, uNight; uniform int uZone; in vec3 vW; layout(location = 0) out vec4 o;
float sq(float x){ return x * x; }
vec4 soft(vec2 p){ return texture(uDet, vec3(p, ${SOFT}.)); }
float box(float x, float a, float b, float w){ return clamp((min(x + .5 * w, b) - max(x - .5 * w, a)) / w, 0., 1.); }
/** Shadow of the aircraft, wide and soft enough to pass for a real one. */
float shadowAt(vec3 p){ if (uHasShadow < .5) return 1.; vec3 q = (uShadowM * vec4(p, 1.)).xyz; if (q.x < 0. || q.x > 1. || q.y < 0. || q.y > 1. || q.z > 1.) return 1.; float s = 0.; for (int i = 0; i < 8; i++){ float a = float(i) * 2.4, r = sqrt(float(i) + .5) * .00075; s += textureGrad(uShadow, vec3(q.xy + vec2(cos(a), sin(a)) * r, q.z - .0006), vec2(0.), vec2(0.)); } return s / 8.; }
/** Reflection of a row of edge lights at x = at, one every 60 m. */
vec3 lampRow(vec3 P, vec3 R, float at, float rough){ vec3 c = vec3(0.); float rx = abs(R.x) < 1e-4 ? 1e-4 : R.x, z = P.z + (at - P.x) / rx * R.z, i0 = floor((Z0 - z) / 60. + .5); vec2 dir = normalize(R.xz);
  for (int k = -1; k <= 1; k++){ float i = i0 + float(k); if (i < 0. || i > 46.) continue; vec3 l = vec3(at, .42, Z0 - i * 60.) - P; float d = length(l.xz); if (dot(l.xz, dir) < 0.) continue; float h = (l.x * dir.y - l.z * dir.x) / d, v = l.y / d - R.y; float sh = .16 / d + .0012 + rough * .006, sv = .12 / d + .002 + rough * .055; c += exp(-h * h / (sh * sh) - v * v / (sv * sv)) * min(1., .16 / d / sh) * min(1., .35 / d / sv * 3.) * (Z0 - i * 60. < Z1 + 600. ? vec3(1., .7, .25) : vec3(1., .87, .66)); } return c; }

void main(){
  vec2 p = vW.xz; vec3 V = normalize(uCamPos - vW); float dist = length(uCamPos - vW), fx = fwidth(p.x), fz = fwidth(p.y); vec2 suv = gl_FragCoord.xy / uResolution;
  vec4 s1 = soft(p / 163.), s2 = soft(p.yx / 37. + .3), s3 = soft(p / 6.3), lines = soft(vec2(p.x / 9., p.y / 210.)), fine = soft(vec2(p.x / 2.6, p.y / 95. + .4)); vec4 stone = texture(uDet, vec3(p / 1.35, ${SCREE}.)), stone2 = texture(uDet, vec3(p.yx / 4.7, ${SCREE}.));
  float pave = paved(p), soften = max(fx, fz) * .6, edge = smoothstep(-.35 - soften, .15 + soften, pave + (s3.r - .5) * .9), ax = abs(p.x), inside = Z0 - p.y; bool runway = ax < HALF + 7.5 && p.y < Z0 + 60. && p.y > Z1 - 60.;
  float sun = textureLod(uCNear, (p + vec2(6144., 26624.)) / vec2(12288., 32768.), 0.).r * shadowAt(vec3(p.x, 0., p.y)); vec3 amb = uSkyColor * mix(1., .8, uNight);

  // Aged asphalt: paving lanes, squares cut out and filled again, sealed cracks, rubber where wheels touch down, worn paint.
  vec2 lane = vec2(p.x / 7.5, p.y / 46.); float row = floor(lane.x + .5), at = lane.y + hash12(vec2(row, 3.)) * 7.; vec2 id = vec2(row, floor(at)); float patch_ = step(.8, hash12(id + 11.)), tone = hash12(id * 1.3 + 2.);
  vec3 tar = vec3(.088, .087, .085) * (.72 + .56 * s1.r) * (.82 + .36 * s2.g) * (.88 + .24 * tone) * mix(1., .62, patch_); tar *= .5 + 1.0 * mix(stone.a, .5, smoothstep(.004, .02, fz * .2)) * .6 + .22 * stone2.a;
  if (!runway && p.x > 100.) tar = mix(tar, vec3(.17, .165, .155) * (.7 + .6 * s2.r), step(${(APRON.x0 - 2).toFixed(1)}, p.x));
  float seam = 1. - smoothstep(.0, .035 + fx, abs(fract(lane.x) - .5) * 7.5 < .0 ? 1. : abs(abs(fract(lane.x) - .5) * 7.5) ), cross_ = 1. - smoothstep(0., .04 + fz * .5, min(fract(at), 1. - fract(at)) * 46.);
  float crack = (1. - smoothstep(.0, .012 + fz * .02, abs(s2.b - .5 + .1 * (s3.g - .5)))) * step(.52, s1.g) * smoothstep(.12, .03, fz); float sealed = clamp(max(max(seam * .8, cross_ * step(.4, tone)), crack), 0., 1.) * min(1., .05 / max(fx, .02)); tar *= 1. - .55 * sealed;
  float down = box(inside, 60., 900., 80.) * smoothstep(900., 320., inside) + .8 * box(-inside + 2800., 60., 900., 80.); float rubber = 0.;
  if (runway){ float track = exp(-sq((ax - 4.4) / 2.6)) + .45 * exp(-ax * ax / 5.); rubber = clamp(down * track * (.35 + 1.3 * smoothstep(.38, .72, fine.r) + .7 * (lines.g - .5)), 0., 1.); tar = mix(tar, vec3(.018), rubber * .82); }

  float paint = 0.;
  if (ax < HALF + .6 && p.y < Z0 && p.y > Z1){
    float far_ = 2800. - inside, e = min(inside, far_), side = box(ax, HALF - .95, HALF - .05, fx), mid = box(ax, -1., .23, fx) * box(mod(inside - 92., 50.), 0., 30., fz) * step(92., e);
    float keys = box(e, 6., 36., fz) * step(ax, 21.4) * step(1.6, ax) * box(mod(ax - 1.8, 3.6), 0., 1.8, fx), aim = box(e, 300., 350., fz) * box(ax, 6., 14., fx);
    float zone_ = 0.; for (int k = 1; k <= 5; k++){ float z = k == 1 ? 150. : 150. * float(k + 1); float n = k == 1 ? 3. : k < 4 ? 2. : 1.; zone_ = max(zone_, box(e, z, z + 22.5, fz) * step(ax, 8.4 + n * 2.7 - .9) * step(8.4, ax) * box(mod(ax - 8.4, 2.7), 0., 1.8, fx)); }
    paint = max(max(side, mid), max(max(keys, aim), max(zone_, box(e, 1.2, 3., fz)))); 
  } else if (!runway){ float tx = abs(p.x - TAXI + .8 * 0.); paint = (box(tx, -1., .12, fx) * step(p.y, -40.) * step(-2200., p.y) + box(abs(tx - 11.), 0., .09, fx)) * step(p.x, ${APRON.x0.toFixed(1)}); }
  float worn = smoothstep(.2, .62, s3.b * .45 + s2.a * .35 + stone.b * .4 + .06) * (1. - .75 * rubber) * (1. - .5 * sealed); vec3 dye = runway ? vec3(.66, .66, .63) : vec3(.5, .33, .04); tar = mix(tar, dye * (.75 + .4 * s3.g), paint * mix(.35, .95, worn));

  // Rain that has not drained: thin film nearly everywhere, puddles where the surface has sunk.
  float sink = s2.r * .5 + s1.b * .42 + .16 * s3.r + .07 * exp(-sq((ax - 4.6) / 1.4)) + .05 * smoothstep(16., 22., ax) * float(runway) - .05 * patch_ - .02 * crack;
  float level = uZone == 0 ? .6 : uZone == 1 ? .61 : .6, blur = fwidth(sink) * .8, pool = smoothstep(level - blur, level + .03 + blur, sink) , film = clamp(.55 + .9 * (sink - level + .12) / .2, .3, 1.); if (!runway) film *= .85;
  vec3 dry = tar * mix(1., mix(.55, .85, paint * worn), film); dry = mix(dry, dry * .6, pool);

  // Grass beside it.
  vec4 m1 = texture(uDet, vec3(p / 3.1, ${MEADOW}.)), m2 = texture(uDet, vec3(p.yx / 23., ${MEADOW}.)); float parch = dryness(uZone, soft(p / 211.), soft(T2 * p / 1370.), soft(T1 * p / 9100.)); vec4 m3 = texture(uDet, vec3(p / (uZone == 0 ? 58. : uZone == 1 ? 47. : 61.), ${MEADOW}.)), m4 = texture(uDet, vec3(T1 * p / (uZone == 0 ? 307. : uZone == 1 ? 283. : 337.), ${MEADOW}.));
  vec3 mown = turf(uZone, parch) * (.62 + .5 * m3.a + .36 * m4.a) * (.55 + .5 * m1.a + .4 * m2.a) * (1. + .07 * sign(sin(p.x * .42)) * smoothstep(1.5, .3, fx)), grass = mown; if (uZone == 0) grass = mix(grass, vec3(.42, .45, .49), .4 * (1. - sun) * smoothstep(.35, .7, m2.a));
  grass = mix(grass, vec3(.07, .058, .042), .8 * smoothstep(-1.4, -.1, pave + (s3.a - .5) * 2.)); vec3 gn = normalize(vec3(-(m1.r - .5) * 1.4 - (m2.r - .5) - (m3.r - .5) * 1.2, 1., -(m1.g - .5) * 1.4 - (m2.g - .5) - (m3.g - .5) * 1.2));

  float rough = mix(mix(.75, .45, film), .03, pool); vec2 b = ((stone.rg - .5) * .5 + (stone2.gr - .5) * .35) * (1. - pool) * smoothstep(.06, .004, fz * .1) * .5; b += (s3.rg - .5) * .006 * pool; vec3 N = normalize(vec3(-b.x, 1., -b.y));
  vec3 alb = mix(grass, dry, edge), Nd = normalize(mix(gn, N, edge)); vec3 lamps = vec3(1., .8, .55) * uNight * .9 * smoothstep(${(APRON.x0 - 60).toFixed(1)}, ${(APRON.x0 + 30).toFixed(1)}, p.x) * smoothstep(-1800., -1500., p.y) * smoothstep(-200., -420., p.y);
  vec3 behind = skyRadiance(normalize(vec3(-V.x, .22, -V.z)));                    // blades let the bright horizon through
  vec3 c = alb * (uSunColor / TG_PI * max(dot(Nd, uSunDir), 0.) * sun + amb * mix(.8, 1., edge) + behind * .5 * uNight * (1. - edge) * (1. - clamp(V.y, 0., 1.)) + lamps);
  if (edge > .02){
    float grain = textureLod(uBlue, gl_FragCoord.xy / 64., 0.).r; vec3 Nr = normalize(vec3(-b.x * .22, 1., -b.y * .22)), R = reflect(-V, Nr); R.y = max(R.y, .0015); float cosv = max(dot(V, vec3(0., 1., 0.)), .0), F = .02 + .98 * pow(clamp(1. - cosv, 0., 1.), 5.) ; F *= mix(.4 * film * (.75 + .5 * mix(stone.b, .5, smoothstep(.01, .06, fz * .3))), 1., pool) * mix(1., .72, rough * smoothstep(0., .3, cosv)) * (1. - .12 * paint * worn) * (1. - .35 * rubber * (1. - pool));
    vec4 m = mirror(vW + vec3(0., .01, 0.), R, grain, rough); vec3 seen = m.rgb + (lampRow(vW, R, ${(HALF + 1.7).toFixed(1)}, rough) + lampRow(vW, R, ${(-HALF - 1.7).toFixed(1)}, rough)) * mix(26., 90., uNight);
    vec3 H = normalize(uSunDir + V); float nh = max(dot(Nr, H), 0.); vec2 al = vec2(.1024, .0012), dd = nh * nh * (al - 1.) + 1., lobe = al / (TG_PI * dd * dd);   // damp and flooded parts each keep their own highlight: a blend of the two would glow at the rim
    vec3 spec = uSunColor * sun * min(mix(lobe.x * film, lobe.y, pool), 400.) * .25 / max(.12, cosv + .1) * max(uSunDir.y, 0.); c = mix(c, c * (1. - F * .8) + seen * F + min(spec * (.04 + F), vec3(60.)), edge);
  }
  c = applyAir(c, vW); float fade = smoothstep(${SIDE.toFixed(1)}, ${(SIDE - 14).toFixed(1)}, ax) * smoothstep(${(START + 256).toFixed(1)}, ${(START + 200).toFixed(1)}, p.y) * smoothstep(${(END - 256).toFixed(1)}, ${(END - 200).toFixed(1)}, p.y);
  o = vec4(mix(textureLod(uSceneColor, suv, 0.).rgb, c, max(fade, step(.2, pave))), 1.);
}`;

const GRASS_VERT = /* glsl */ `${COMMON}${FIELD}
uniform vec2 uMid; uniform int uZone; uniform highp sampler2DArray uDet; uniform sampler2D uCNear; out vec3 vC; out vec3 vW;
void main(){
  const float S = .44; const int M = 250; int id = gl_InstanceID; vec2 cell = floor(uMid / S) + vec2(float(id % M), float(id / M)) - float(M) * .5; vec2 r = hash22(cell), q = hash22(cell + 71.3), p = (cell + r) * S; float edge = paved(p), d = distance(p, uMid), k = float(gl_VertexID / 3);
  float tall = mix(.07, .27, q.x * q.x) * smoothstep(-.1, -1.6, edge) * smoothstep(${(110 * 0.5).toFixed(1)}, 40., d) * (abs(p.x) < ${(SIDE - 6).toFixed(1)} ? 1. : 0.) * step(p.y, ${(START + 190).toFixed(1)}) * step(${(END - 190).toFixed(1)}, p.y); float parch = dryness(uZone, textureLod(uDet, vec3(p / 211., ${SOFT}.), 0.), textureLod(uDet, vec3(T2 * p / 1370., ${SOFT}.), 0.), textureLod(uDet, vec3(T1 * p / 9100., ${SOFT}.), 0.));
  vec2 h = hash22(vec2(k * 7.1, 3.) + cell) - .5; float a = h.x * 12., tip = float(gl_VertexID % 3 == 2), sgn = float(gl_VertexID % 3) - .5; vec3 w = vec3(p.x + h.x * .3, 0., p.y + h.y * .3); vec3 to = uCamPos - w; float far_ = length(to); vec2 side = normalize(vec2(to.z, -to.x));
  float wide = max(.011, far_ * .0011); w.xz += side * (1. - tip) * sgn * wide; float bend = .35 * tall * (1. + sin(uTime * 2.3 + p.x * .8 + p.y * .5) * .35); w += tip * vec3(cos(a) * bend + .3 * bend, tall * (.7 + .6 * abs(h.y) * 2.), sin(a) * bend); vW = w;
  float sun = textureLod(uCNear, (p + vec2(6144., 26624.)) / vec2(12288., 32768.), 0.).r; vec3 alb = turf(uZone, clamp(parch + (q.y - .5) * .7, 0., 1.)) * mix(.45, 1.35, tip) * (.7 + .6 * q.y); if (uZone == 0) alb = mix(alb, vec3(.42, .45, .49), .4 * (1. - sun) * tip);
  vec3 V = normalize(to); float thru = pow(max(dot(-V, uSunDir), 0.), 4.); vC = alb * (uSunColor / TG_PI * sun * (max(uSunDir.y, 0.) * .6 + .35 * max(dot(uSunDir.xz, vec2(cos(a), sin(a))), 0.) + thru * vec3(1.3, 1.2, .5) * tip) + uSkyColor * mix(.45, 1., tip)); gl_Position = projectionMatrix * viewMatrix * vec4(w, 1.); if (tall < .02) gl_Position = vec4(2., 2., 2., 1.);
}`;

const LIGHT_VERT = /* glsl */ `${COMMON}
in vec4 aLamp; uniform float uNight; out vec3 vC;                       // w: 0 white, 1 centre line, 2 threshold, 3 end, 4 approach, 5 path, 6 taxiway, 7 mast
void main(){
  vec3 p = aLamp.xyz, to = uCamPos - p; float d = length(to), kind = aLamp.w, ahead = to.z / d, beam = .25 + .75 * pow(abs(ahead), 6.), wide = .15, power = 1.; vec3 c = vec3(1., .87, .66); to /= d;
  if (kind < .5){ if (p.z < ${(END + 600).toFixed(1)} && ahead > 0.) c = vec3(1., .66, .2); }
  else if (kind < 1.5){ wide = .1; power = .8; float left = p.z - (${END.toFixed(1)}); if (ahead > 0.) c = left < 300. || (left < 900. && fract((p.z + 5000.) / 30.) < .5) ? vec3(1., .05, .02) : vec3(1., .92, .78); }
  else if (kind < 2.5) c = ahead > 0. ? vec3(.06, 1., .38) : vec3(1., .05, .02); else if (kind < 3.5) c = ahead > 0. ? vec3(1., .05, .02) : vec3(.06, 1., .38);
  else if (kind < 4.5){ power = 1.5; beam = .15 + .85 * smoothstep(.2, 1., ahead); } else if (kind < 5.5){ float a = degrees(asin(to.y)), i = floor((-p.x - 41.) / 9.); c = a > 2.5 + i * .33 ? vec3(1., .9, .75) : vec3(1., .05, .02); power = 2.; wide = .3; beam = step(0., ahead); }
  else if (kind < 6.5){ c = vec3(.05, .16, 1.); power = .5; beam = .7; wide = .1; } else { wide = .5; beam = 1.; power = uNight * 2.4; c = vec3(1., .86, .62); }
  gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.); float px = wide * projectionMatrix[1][1] * .5 * uResolution.y / max(gl_Position.w, .5), size = clamp(px * 5., 2.4, 64.); vec4 a = airlight(p);
  vC = c * power * beam * a.a * mix(75., 260., uNight) * min(1., px * px * 25. / (size * size)); gl_PointSize = size; vec4 q = projectionMatrix * viewMatrix * vec4(p + to * min(d * .5, .5 + .03 * d), 1.); gl_Position.z = q.z / q.w * gl_Position.w; if (power * beam <= 0.) gl_Position = vec4(2., 2., 2., 1.);
}`;
const LIGHT_FRAG = 'precision highp float; in vec3 vC; layout(location = 0) out vec4 o; void main(){ vec2 d = gl_PointCoord * 2. - 1.; float r = dot(d, d); if (r > 1.) discard; o = vec4(vC * (exp(-r * 26.) + .006 * (1. - r) * (1. - r)), 1.); }';

const RIVER_VERT = /* glsl */ `${NOISE}${RIVER_GLSL} out vec3 vW; void main(){ float z = position.z; vec3 p = vec3(riverX(z) + position.x * (riverW(z) + 60.), ${RIVER_Y.toFixed(2)}, z); vW = p; float d = distance(p, cameraPosition); p += (cameraPosition - p) * .02 * smoothstep(2500., 6000., d); gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.); }`;
const riverFrag = (shape: string, gap: string): string => /* glsl */ `precision highp float; precision highp int; precision highp sampler2DArray;
${COMMON}${MIRROR}${shape}
uniform sampler2DArray uDet; uniform sampler2D uCNear; in vec3 vW; layout(location = 0) out vec4 o;
void main(){
  ${gap}
  vec2 p = vW.xz, uv = gl_FragCoord.xy / uResolution; vec3 V = normalize(uCamPos - vW); float dist = length(uCamPos - vW), bed = viewZ(textureLod(uSceneDepth, uv, 0.).r), here = viewZ(gl_FragCoord.z), deep = max(bed - here, 0.) * V.y / max(here / dist, .1);
  vec4 a = texture(uDet, vec3(p / 41. + vec2(.011, .021) * uTime, ${SOFT}.)), b = texture(uDet, vec3(p.yx / 13. + vec2(-.02, .03) * uTime, ${SOFT}.)), w = texture(uDet, vec3(p / 700., ${SOFT}.)); float wind = smoothstep(.42, .66, w.r); vec2 g = ((a.rg - .5) * .5 + (b.gb - .5) * .5) * mix(.012, .06, wind) * mix(1., .5, smoothstep(500., 4000., dist));
  vec3 N = normalize(vec3(g.x, 1., g.y)), R = reflect(-V, N); R.y = max(R.y, .003); float F = .02 + .98 * pow(clamp(1. - dot(N, V), 0., 1.), 5.); vec4 m = mirror(vW, R, textureLod(uBlue, gl_FragCoord.xy / 64., 0.).r, mix(.12, .7, wind)); float sun = textureLod(uCNear, (p + vec2(6144., 26624.)) / vec2(12288., 32768.), 0.).r;
  vec3 through = textureLod(uSceneColor, uv, 0.).rgb * exp(-deep * vec3(1.5, 1.05, 1.3)), body = vec3(.012, .017, .01) * (uSkyColor + uSunColor / TG_PI * max(uSunDir.y, 0.) * sun); vec3 H = normalize(uSunDir + V); float nh = max(dot(N, H), 0.); vec3 c = mix(through + body * (1. - exp(-deep)), m.rgb, F); c += uSunColor * sun * (1. - m.a) * pow(nh, mix(1800., 500., wind)) * mix(26., 9., wind) * (F + .05);
  // Soft shoreline. Far away the coarse ground cannot hold a narrow bed, so there the river's own shape decides.
  float px = max(fwidth(gap), .5), near_ = smoothstep(0., .03 + 1.5 * fwidth(deep), deep), cover = mix(near_, clamp(.5 - gap / px, 0., 1.), smoothstep(2500., 5000., dist));
  o = vec4(mix(textureLod(uSceneColor, uv, 0.).rgb, applyAir(c, vW), cover), 1.);
}`;

class Runway implements Layer {
  readonly name = 'runway'; readonly stage = 'water' as const; readonly zones: readonly Zone[] = LAND_ZONES; readonly object = new THREE.Group();
  private readonly u: Record<string, THREE.IUniform>;
  private river!: THREE.Mesh; private canal!: THREE.Mesh; private grass!: THREE.Mesh;

  constructor(private readonly engine: Engine) {
    this.u = { ...engine.shared, uDet: { value: null }, uCNear: { value: null }, uShadow: { value: null }, uShadowM: { value: new THREE.Matrix4() }, uHasShadow: { value: 0 }, uNight: { value: 0 }, uZone: { value: 0 }, uSteps: { value: 24 }, uMid: { value: new THREE.Vector2() } };
  }

  async init(f: Frame): Promise<void> {
    await useLand(f); this.u.uDet!.value = detail(f.renderer);
    const mat = (vertexShader: string, fragmentShader: string, more: THREE.ShaderMaterialParameters = {}): THREE.ShaderMaterial => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader, fragmentShader, uniforms: this.u, toneMapped: false, ...more });
    const add = (o: THREE.Object3D, order: number): void => { o.frustumCulled = false; o.renderOrder = order; this.object.add(o); };
    const plane = new THREE.PlaneGeometry(SIDE * 2, START - END + 512, 2, 16); plane.rotateX(-Math.PI / 2); plane.translate(0, 0, (START + END) / 2);
    add(new THREE.Mesh(plane, mat('out vec3 vW; void main(){ vW = position; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.); }', FLOOR_FRAG)), 0);
    const strip = new THREE.PlaneGeometry(2, 31000, 6, 900); strip.rotateX(-Math.PI / 2); strip.translate(0, 0, -10500); this.river = new THREE.Mesh(strip, mat(RIVER_VERT, riverFrag(NOISE + RIVER_GLSL, 'float gap = abs(vW.x - riverX(vW.z) + 14. * gn(vW.xz / 130.)) - riverW(vW.z) + 6.;'))); add(this.river, 1);
    // The city's river has the same water. East of x = 800 the bay takes over, under a bridge. The bay's sheet runs on below this one, so it is drawn a hair nearer.
    const v: number[] = [], ix: number[] = [], pts = RIVER_LINE.map(([x, z]) => new THREE.Vector2(x, z)); pts.forEach((p, i) => { const d = pts[Math.min(i + 1, pts.length - 1)]!.clone().sub(pts[Math.max(i - 1, 0)]!).normalize().multiplyScalar(RIVER_HALF + 0.6); v.push(p.x + d.y, 0, p.y - d.x, p.x - d.y, 0, p.y + d.x); if (i) ix.push(2 * i - 2, 2 * i - 1, 2 * i, 2 * i, 2 * i - 1, 2 * i + 1); });
    const sheet = new THREE.BufferGeometry(); sheet.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); sheet.setIndex(ix); this.canal = new THREE.Mesh(sheet, mat('out vec3 vW; void main(){ vW = position; gl_Position = projectionMatrix * viewMatrix * vec4(mix(position, cameraPosition, .003), 1.); }', riverFrag('', 'if (vW.x > 800.) discard; float gap = -100.;'), { side: THREE.DoubleSide })); add(this.canal, 1);
    const blades = new THREE.InstancedBufferGeometry(); blades.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(36), 3)); blades.instanceCount = 250 * 250; this.grass = new THREE.Mesh(blades, mat(GRASS_VERT, `precision highp float; ${COMMON} in vec3 vC, vW; layout(location = 0) out vec4 o; void main(){ o = vec4(applyAir(vC, vW), 1.); }`, { side: THREE.DoubleSide })); add(this.grass, 2);

    const l: number[] = [], edge = HALF + 1.7;
    for (let z = START; z >= END; z -= 60) l.push(-edge, 0.42, z, 0, edge, 0.42, z, 0);
    for (let z = START - 15; z > END; z -= 15) l.push(0.45, 0.03, z, 1);
    for (let x = -21; x <= 21; x += 3) l.push(x, 0.12, START + 1.5, 2, x, 0.12, END - 1.5, 3);
    for (let z = START - 30; z > START - 900; z -= 30) for (const x of [-12, -10.5, -9, 9, 10.5, 12]) l.push(x, 0.03, z, 1);
    for (let z = START + 40; z < START + 200; z += 30) for (const x of [-2, -1, 0, 1, 2]) l.push(x, 0.5, z, 4);
    for (const x of [-42, -51, -60, -69]) l.push(x, 0.7, START - 320, 5);
    for (let z = -40; z > -2200; z -= 30) l.push(TAXI - 12.5, 0.35, z, 6, TAXI + 12.5, 0.35, z, 6);
    const lamps = new THREE.BufferGeometry(); lamps.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array((l.length / 4) * 3), 3)); lamps.setAttribute('aLamp', new THREE.Float32BufferAttribute(l, 4));
    add(new THREE.Points(lamps, mat(LIGHT_VERT, LIGHT_FRAG, { transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor })), 5);
    // The lamps themselves: a short stem and a glass cap.
    const cap = new THREE.CylinderGeometry(0.055, 0.075, 0.12, 10).translate(0, 0.4, 0), stem = new THREE.CylinderGeometry(0.035, 0.05, 0.36, 8).translate(0, 0.18, 0), P: number[] = [], N: number[] = [], C: number[] = [], I: number[] = [];
    for (const [g, k] of [[stem, 0], [cap, 1]] as const) { const o = P.length / 3; P.push(...g.getAttribute('position').array); N.push(...g.getAttribute('normal').array); for (let i = 0; i < g.getAttribute('position').count; i++) C.push(k); for (const i of g.getIndex()!.array) I.push(i + o); }
    const pins = new THREE.InstancedBufferGeometry(); pins.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); pins.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); pins.setAttribute('aCap', new THREE.Float32BufferAttribute(C, 1)); pins.setIndex(I); const at: number[] = []; for (let i = 0; i < l.length; i += 4) if (l[i + 3] === 0 || l[i + 3] === 6) at.push(l[i]!, l[i + 2]!); pins.setAttribute('aAt', new THREE.InstancedBufferAttribute(new Float32Array(at), 2)); pins.instanceCount = at.length / 2;
    add(new THREE.Mesh(pins, mat('in float aCap; in vec2 aAt; out vec3 vN, vW; out float vK; void main(){ vN = normal; vK = aCap; vW = position + vec3(aAt.x, 0., aAt.y); gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.); }', `precision highp float; ${COMMON} in vec3 vN, vW; in float vK; uniform sampler2D uCNear; layout(location = 0) out vec4 o; void main(){ vec3 n = normalize(vN), alb = mix(vec3(.4, .2, .02), vec3(.3), vK); float sun = textureLod(uCNear, (vW.xz + vec2(6144., 26624.)) / vec2(12288., 32768.), 0.).r; vec3 V = normalize(uCamPos - vW); vec3 c = alb * (uSunColor / TG_PI * max(dot(n, uSunDir), 0.) * sun + uSkyColor * (.6 + .4 * n.y)) + vK * skyRadiance(reflect(-V, n)) * .15; o = vec4(applyAir(c, vW), 1.); }`)), 3);
    await f.renderer.compileAsync(this.object, new THREE.Camera());
  }

  update(f: Frame): void {
    const u = this.u, zone = f.zone as (typeof LAND_ZONES)[number], c = f.camera.position; u.uCNear!.value = land(zone).cover[1]; u.uZone!.value = LAND_ZONES.indexOf(zone); u.uSteps!.value = f.quality.ssrSteps;
    u.uNight!.value = 1 - THREE.MathUtils.smoothstep(f.light.sunDir.y, 0.02, 0.16);
    this.river.visible = zone === 'valley'; this.canal.visible = zone === 'city'; this.grass.visible = c.y < 45 && f.quality.tier > 0;
    const d = f.camera.getWorldDirection(new THREE.Vector3()), k = 34 / Math.max(0.3, Math.hypot(d.x, d.z)); (u.uMid!.value as THREE.Vector2).set(c.x + d.x * k, c.z + d.z * k);
    // The engine's own sun shadow, so that an aircraft on the runway sits on it.
    const s = this.engine['sun'].shadow, map = s.map?.depthTexture ?? null, ok = !!map && map.compareFunction !== null; u.uShadow!.value = ok ? map : null; u.uHasShadow!.value = ok ? 1 : 0; u.uShadowM!.value = s.matrix;
  }
}

export const create = (engine: Engine): Layer => new Runway(engine);
