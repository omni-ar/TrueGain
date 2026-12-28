/** GLSL shared by every custom material. Add `${COMMON}` after the precision line and spread `engine.shared` into the uniforms. */

export const COMMON = /* glsl */ `
#ifndef TG_COMMON
#define TG_COMMON
uniform float uTime; uniform vec3 uCamPos; uniform vec3 uSunDir; uniform vec3 uSunColor; uniform vec3 uSkyColor; uniform vec2 uHaze;
uniform sampler2D uSkyLUT; uniform sampler2D uSceneColor; uniform sampler2D uSceneDepth; uniform vec2 uResolution; uniform vec2 uNearFar;
uniform mat4 uViewProj; uniform mat4 uInvViewProj; uniform sampler2D uBlue; uniform float uFrame;
const float TG_PI = 3.14159265359;

float hash12(vec2 p){ vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec2 hash22(vec2 p){ vec3 q = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973)); q += dot(q, q.yzx + 33.33); return fract((q.xx + q.yz) * q.zy); }
float hash13(vec3 p){ p = fract(p * .1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }

/** Sky light arriving from a direction, without the sun disc. Below the horizon it returns the horizon colour. */
vec2 skyUV(vec3 d){ float y = clamp(d.y, -1., 1.); return vec2(atan(d.x, d.z) / (2. * TG_PI) + .5, .5 + .5 * sign(y) * sqrt(abs(y))); }
vec3 skyRadiance(vec3 d){ d.y = max(d.y, .002); return textureLod(uSkyLUT, skyUV(normalize(d)), 0.).rgb; }

float phaseHG(float c, float g){ float k = 1. + g * g - 2. * g * c; return (1. - g * g) / (4. * TG_PI * k * sqrt(k)); }

/** Air between the camera and a point: how much light survives in a, light added by haze in rgb. */
vec4 airlight(vec3 wp){
  vec3 v = wp - uCamPos; float d = length(v); vec3 r = v / max(d, 1e-3);
  float h = uHaze.y, a = -uCamPos.y / h, b = -v.y / h;
  float k = abs(b) < 1e-3 ? 1. : (1. - exp(b)) / -b;
  float t = exp(-uHaze.x * d * exp(clamp(a, -20., 4.)) * k);
  vec3 sky = skyRadiance(normalize(vec3(r.x, max(r.y, .03), r.z)));
  vec3 glow = uSunColor * phaseHG(dot(r, uSunDir), .72) * .35;
  return vec4((sky + glow) * (1. - t), t);
}
vec3 applyAir(vec3 c, vec3 wp){ vec4 a = airlight(wp); return c * a.a + a.rgb; }

float viewZ(float depth){ float n = uNearFar.x, f = uNearFar.y; return n * f / (f - depth * (f - n)); }      // metres in front of the camera
vec3 worldAt(vec2 uv, float depth){ vec4 p = uInvViewProj * vec4(vec3(uv, depth) * 2. - 1., 1.); return p.xyz / p.w; }
#endif
`;

export const FULLSCREEN_VERT = /* glsl */ `
out vec2 vUv;
void main(){ vUv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(vUv * 2. - 1., 1., 1.); }
`;
