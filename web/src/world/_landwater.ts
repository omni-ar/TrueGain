/** Mirror reflections from the image that has already been drawn, with the sky wherever the ray leaves it. */
export const MIRROR = /* glsl */ `
uniform int uSteps;
/** For rays that leave the picture: whatever stands far off in that direction, taken from the nearest column still in view. */
vec3 yonder(vec3 P, vec3 R, vec3 sky){ vec4 f = uViewProj * vec4(P + R * 6000., 1.); if (f.w <= 0.) return sky; vec2 uv = f.xy / f.w * .5 + .5; if (uv.y > .98 || uv.y < .02) return sky; uv.x = clamp(uv.x, .012, .988);
  for (int i = 0; i < 9; i++){ if (viewZ(textureLod(uSceneDepth, uv, 0.).r) > 150.) return min(textureLod(uSceneColor, uv, 0.).rgb, vec3(200.)); uv.y += .04; if (uv.y > .98) break; }   // an aircraft stands in the way: look over it
  return sky; }
/** rgb: what the ray meets. a: 1 when it met something in the picture. rough spreads the sample upwards and downwards, as wet ground does. */
vec4 mirror(vec3 P, vec3 R, float jitter, float rough){
  vec3 sky = skyRadiance(R); if (uSteps < 1) return vec4(sky, 0.);
  float from = length(P - uCamPos), st = max(.18, from * .012), t = st * (.35 + .9 * jitter), last = 0.; bool hit = false; vec2 at = vec2(0.);
  for (int i = 0; i < 40; i++){
    if (i >= uSteps) break;
    vec4 c = uViewProj * vec4(P + R * t, 1.); if (c.w <= .2) break; vec2 uv = c.xy / c.w * .5 + .5; if (uv.x < 0. || uv.x > 1. || uv.y < 0. || uv.y > 1.) break;
    float d = textureLod(uSceneDepth, uv, 0.).r, z = viewZ(d), over = c.w - z;
    if (d < .99999 && over > 0. && over < max((t - last) * 2.2, from * .02 + .5)){ hit = true; at = uv; break; }
    last = t; st *= 1.23; t += st;
  }
  if (!hit) return vec4(yonder(P, R, sky), 0.);
  for (int i = 0; i < 8; i++){ float m = .5 * (last + t); vec4 c = uViewProj * vec4(P + R * m, 1.); vec2 uv = c.xy / c.w * .5 + .5; if (c.w > viewZ(textureLod(uSceneDepth, uv, 0.).r)){ t = m; at = uv; } else last = m; }
  // Close by, a ray that slipped behind something has not met it. Follow it until something farther away stops it.
  vec4 e4 = uViewProj * vec4(P + R * t, 1.); float past = e4.w - viewZ(textureLod(uSceneDepth, at, 0.).r);
  if (t < 260. && past > .3 + .003 * t){
    float front = e4.w - past + 20.; hit = false;
    for (int i = 0; i < 24; i++){ st *= 1.23; t += st; vec4 c = uViewProj * vec4(P + R * t, 1.); if (c.w <= .2) break; vec2 uv = c.xy / c.w * .5 + .5; if (uv.x < 0. || uv.x > 1. || uv.y < 0. || uv.y > 1.) break; float z = viewZ(textureLod(uSceneDepth, uv, 0.).r); if (z > front && c.w > z){ hit = true; at = uv; break; } }
    if (!hit) return vec4(yonder(P, R, sky), 0.);
  }
  float r = rough * .11 * t / (t + from); vec3 s = textureLod(uSceneColor, at, 0.).rgb;
  if (r > .0006){ s *= .34; for (int i = 1; i <= 3; i++){ float k = (float(i) - .5 + jitter) / 3.5 * r; s += .11 * (min(textureLod(uSceneColor, clamp(at + vec2(k * .12, k), 0., 1.), 0.).rgb, 60.) + min(textureLod(uSceneColor, clamp(at - vec2(k * .12, k), 0., 1.), 0.).rgb, 60.)); } }
  vec2 e = smoothstep(vec2(0.), vec2(.07, .04), at) * smoothstep(vec2(0.), vec2(.07, .04), 1. - at); float k = e.x * e.y; return vec4(k > .999 ? min(s, vec3(200.)) : mix(yonder(P, R, sky), min(s, vec3(200.)), k), k); }
`;
