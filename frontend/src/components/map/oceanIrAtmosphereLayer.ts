import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";

/**
 * Inversion exacte d'une matrice 4x4 column-major (convention WebGL / gl-matrix).
 */
function invertMat4(m: ArrayLike<number>, out: Float32Array): boolean {
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-14) return false;
  det = 1.0 / det;

  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return true;
}

const VERT_GLSL_300 = `#version 300 es
precision highp float;
in vec2 a_pos;
uniform mat4 u_inv_proj_matrix;
out vec3 v_view_dir;
void main() {
  v_view_dir = (u_inv_proj_matrix * vec4(a_pos, 0.0, 1.0)).xyz;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

const FRAG_GLSL_300 = `#version 300 es
precision highp float;
in vec3 v_view_dir;
uniform vec3 u_globe_position;
uniform float u_globe_radius;
uniform float u_blend;
uniform float u_inner_strength;
out vec4 fragColor;

void main() {
  if (u_blend <= 0.001 || u_globe_radius <= 0.0) {
    discard;
  }

  vec3 rd = normalize(v_view_dir);
  float tClosest = dot(u_globe_position, rd);
  if (tClosest <= 0.0) {
    discard;
  }

  float centerDistSq = dot(u_globe_position, u_globe_position);
  float d2 = max(0.0, centerDistSq - tClosest * tClosest);
  float perpDist = sqrt(d2);
  float rho = perpDist / u_globe_radius;

  // Au-delà de la couronne atmosphérique externe -> laisse le ciel étoilé #353535 intact
  if (rho >= 1.055) {
    discard;
  }

  // Direction d'éclairage studio OceanIR (haut-gauche avant en espace caméra)
  vec3 lightDir = normalize(vec3(-0.62, 0.64, 0.45));

  if (rho <= 1.0) {
    float thc = sqrt(max(0.0, u_globe_radius * u_globe_radius - d2));
    float tHit = tClosest - thc;
    if (tHit <= 0.0) {
      discard;
    }

    vec3 hitPos = rd * tHit;
    vec3 N = normalize(hitPos - u_globe_position);
    float mu = clamp(dot(N, -rd), 0.0, 1.0);
    float fresnel = 1.0 - mu;
    float ndotl = dot(N, lightDir);

    // 1. Illumination directionnelle douce haut-gauche + ombre profonde bas-droite
    float keyLit = smoothstep(-0.15, 0.92, ndotl);
    float shadowSide = smoothstep(0.18, -0.78, ndotl);

    // 2. Voile atmosphérique interne concentrique OceanIR (mêlant gradient lisse et paliers subtils)
    float limbZone = smoothstep(0.56, 1.0, rho);
    float steppedLimb = floor(limbZone * 7.0 + 0.35) / 7.0;
    float concentricHaze = mix(pow(fresnel, 2.15), steppedLimb * limbZone, 0.34);
    float directionalLimbBoost = 0.66 + 0.44 * smoothstep(-0.55, 0.85, ndotl);

    float hazeAlpha = clamp(concentricHaze * 0.36 * directionalLimbBoost * u_inner_strength, 0.0, 0.52);
    float litAlpha = keyLit * (0.048 + 0.055 * pow(fresnel, 1.4)) * u_inner_strength;
    float shadowAlpha = shadowSide * 0.21 * (1.0 - 0.55 * limbZone) * u_inner_strength;

    // 3. Liseré argenté fin et net sur la circonférence exacte du globe (rho ~ 0.992..1.000)
    float innerRim = smoothstep(0.985, 0.999, rho) * (0.72 + 0.28 * smoothstep(-0.4, 0.8, ndotl));
    float rimAlpha = innerRim * 0.34;

    // Composition prémultipliée sur le globe (préserve alpha de destination = 1.0)
    vec3 accumRgb = vec3(0.0);
    float remain = 1.0;

    // Ombre d'abord (assombrit vers le noir profond #080808 côté mer d'Arabie / océan Indien)
    float aShadow = shadowAlpha * u_blend;
    remain *= (1.0 - aShadow);

    // Lumière diffuse argentée haut-gauche
    float aLit = litAlpha * u_blend;
    accumRgb += vec3(0.82, 0.82, 0.83) * aLit * remain;
    remain *= (1.0 - aLit);

    // Brume atmosphérique concentrique grise vers le limbe
    float aHaze = hazeAlpha * u_blend;
    vec3 hazeTone = mix(vec3(0.28, 0.28, 0.28), vec3(0.46, 0.46, 0.47), smoothstep(0.72, 1.0, rho));
    accumRgb += hazeTone * aHaze * remain;
    remain *= (1.0 - aHaze);

    // Liseré horizon argenté
    float aRim = rimAlpha * u_blend;
    accumRgb += vec3(0.62, 0.62, 0.63) * aRim * remain;
    remain *= (1.0 - aRim);

    float totalAlpha = 1.0 - remain;
    fragColor = vec4(accumRgb, totalAlpha);
    return;
  }

  // Halo atmosphérique externe subtil juste autour du limbe (1.000 < rho < 1.055)
  vec3 closestPt = rd * tClosest - u_globe_position;
  vec3 edgeNormal = normalize(closestPt);
  float edgeLight = 0.68 + 0.32 * smoothstep(-0.5, 0.85, dot(edgeNormal, lightDir));

  float outerDist = (rho - 1.0) / 0.055;
  float crispOuterRim = exp(-outerDist * 11.5) * 0.32;
  float softOuterHalo = pow(max(0.0, 1.0 - outerDist), 2.6) * 0.11;
  float outerAlpha = clamp((crispOuterRim + softOuterHalo) * edgeLight * u_blend, 0.0, 0.42);

  vec3 outerColor = vec3(0.56, 0.56, 0.57);
  fragColor = vec4(outerColor * outerAlpha, outerAlpha);
}
`;

const VERT_GLSL_100 = `
precision highp float;
attribute vec2 a_pos;
uniform mat4 u_inv_proj_matrix;
varying vec3 v_view_dir;
void main() {
  v_view_dir = (u_inv_proj_matrix * vec4(a_pos, 0.0, 1.0)).xyz;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

const FRAG_GLSL_100 = `
precision highp float;
varying vec3 v_view_dir;
uniform vec3 u_globe_position;
uniform float u_globe_radius;
uniform float u_blend;
uniform float u_inner_strength;

void main() {
  if (u_blend <= 0.001 || u_globe_radius <= 0.0) {
    discard;
  }
  vec3 rd = normalize(v_view_dir);
  float tClosest = dot(u_globe_position, rd);
  if (tClosest <= 0.0) {
    discard;
  }
  float centerDistSq = dot(u_globe_position, u_globe_position);
  float d2 = max(0.0, centerDistSq - tClosest * tClosest);
  float rho = sqrt(d2) / u_globe_radius;
  if (rho >= 1.055) {
    discard;
  }
  vec3 lightDir = normalize(vec3(-0.62, 0.64, 0.45));
  if (rho <= 1.0) {
    float thc = sqrt(max(0.0, u_globe_radius * u_globe_radius - d2));
    float tHit = tClosest - thc;
    if (tHit <= 0.0) discard;
    vec3 N = normalize(rd * tHit - u_globe_position);
    float mu = clamp(dot(N, -rd), 0.0, 1.0);
    float fresnel = 1.0 - mu;
    float ndotl = dot(N, lightDir);
    float keyLit = smoothstep(-0.15, 0.92, ndotl);
    float shadowSide = smoothstep(0.18, -0.78, ndotl);
    float limbZone = smoothstep(0.56, 1.0, rho);
    float steppedLimb = floor(limbZone * 7.0 + 0.35) / 7.0;
    float concentricHaze = mix(pow(fresnel, 2.15), steppedLimb * limbZone, 0.34);
    float directionalLimbBoost = 0.66 + 0.44 * smoothstep(-0.55, 0.85, ndotl);
    float hazeAlpha = clamp(concentricHaze * 0.36 * directionalLimbBoost * u_inner_strength, 0.0, 0.52);
    float litAlpha = keyLit * (0.048 + 0.055 * pow(fresnel, 1.4)) * u_inner_strength;
    float shadowAlpha = shadowSide * 0.21 * (1.0 - 0.55 * limbZone) * u_inner_strength;
    float innerRim = smoothstep(0.985, 0.999, rho) * (0.72 + 0.28 * smoothstep(-0.4, 0.8, ndotl));
    float rimAlpha = innerRim * 0.34;
    vec3 accumRgb = vec3(0.0);
    float remain = 1.0;
    remain *= (1.0 - shadowAlpha * u_blend);
    float aLit = litAlpha * u_blend;
    accumRgb += vec3(0.82, 0.82, 0.83) * aLit * remain;
    remain *= (1.0 - aLit);
    float aHaze = hazeAlpha * u_blend;
    vec3 hazeTone = mix(vec3(0.28, 0.28, 0.28), vec3(0.46, 0.46, 0.47), smoothstep(0.72, 1.0, rho));
    accumRgb += hazeTone * aHaze * remain;
    remain *= (1.0 - aHaze);
    float aRim = rimAlpha * u_blend;
    accumRgb += vec3(0.62, 0.62, 0.63) * aRim * remain;
    remain *= (1.0 - aRim);
    gl_FragColor = vec4(accumRgb, 1.0 - remain);
    return;
  }
  vec3 edgeNormal = normalize(rd * tClosest - u_globe_position);
  float edgeLight = 0.68 + 0.32 * smoothstep(-0.5, 0.85, dot(edgeNormal, lightDir));
  float outerDist = (rho - 1.0) / 0.055;
  float outerAlpha = clamp((exp(-outerDist * 11.5) * 0.32 + pow(max(0.0, 1.0 - outerDist), 2.6) * 0.11) * edgeLight * u_blend, 0.0, 0.42);
  vec3 outerColor = vec3(0.56, 0.56, 0.57);
  gl_FragColor = vec4(outerColor * outerAlpha, outerAlpha);
}
`;

function compileShader(
  gl: WebGLRenderingContext | WebGL2RenderingContext,
  type: number,
  source: string
): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

export interface OceanIrAtmosphereLayer extends CustomLayerInterface {
  setSatelliteMode: (isSatellite: boolean) => void;
}

/**
 * Couche WebGL personnalisée MapLibre v5 reproduisant l'éclairage directionnel monochrome,
 * les anneaux atmosphériques concentriques internes et le liseré argenté du globe OceanIR.
 * Insérée sous les labels (`symbol`) pour que les noms de pays/océans restent parfaitement nets.
 */
export function createOceanIrAtmosphereLayer(): OceanIrAtmosphereLayer {
  let mapInstance: MapLibreMap | null = null;
  let program: WebGLProgram | null = null;
  let quadBuffer: WebGLBuffer | null = null;
  let aPosLoc = -1;
  let uInvProjLoc: WebGLUniformLocation | null = null;
  let uGlobePosLoc: WebGLUniformLocation | null = null;
  let uGlobeRadiusLoc: WebGLUniformLocation | null = null;
  let uBlendLoc: WebGLUniformLocation | null = null;
  let uInnerStrengthLoc: WebGLUniformLocation | null = null;
  let satelliteMode = false;

  const invProj = new Float32Array(16);

  return {
    id: "oceanir-globe-lighting",
    type: "custom",
    renderingMode: "2d",

    setSatelliteMode(isSatellite: boolean) {
      satelliteMode = isSatellite;
      mapInstance?.triggerRepaint();
    },

    onAdd(map: MapLibreMap, gl: WebGLRenderingContext | WebGL2RenderingContext) {
      mapInstance = map;
      const isWebGL2 = typeof WebGL2RenderingContext !== "undefined" && gl instanceof WebGL2RenderingContext;
      const vs = compileShader(gl, gl.VERTEX_SHADER, isWebGL2 ? VERT_GLSL_300 : VERT_GLSL_100);
      const fs = compileShader(gl, gl.FRAGMENT_SHADER, isWebGL2 ? FRAG_GLSL_300 : FRAG_GLSL_100);
      if (!vs || !fs) return;

      const prog = gl.createProgram();
      if (!prog) return;
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);

      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        gl.deleteProgram(prog);
        return;
      }

      program = prog;
      aPosLoc = gl.getAttribLocation(prog, "a_pos");
      uInvProjLoc = gl.getUniformLocation(prog, "u_inv_proj_matrix");
      uGlobePosLoc = gl.getUniformLocation(prog, "u_globe_position");
      uGlobeRadiusLoc = gl.getUniformLocation(prog, "u_globe_radius");
      uBlendLoc = gl.getUniformLocation(prog, "u_blend");
      uInnerStrengthLoc = gl.getUniformLocation(prog, "u_inner_strength");

      quadBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
      gl.bufferData(
        gl.ARRAY_BUFFER,
        new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
        gl.STATIC_DRAW
      );
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    },

    render(gl: WebGLRenderingContext | WebGL2RenderingContext, options: CustomRenderMethodInput) {
      if (!program || !quadBuffer || !mapInstance || aPosLoc < 0) return;

      const projTransition = options.defaultProjectionData?.projectionTransition ?? 1;
      const zoom = mapInstance.getZoom();
      const zoomFade = zoom <= 4.8 ? 1.0 : Math.max(0.0, 1.0 - (zoom - 4.8) / 2.6);
      const blend = projTransition * zoomFade;
      if (blend <= 0.002) return;

      if (!invertMat4(options.projectionMatrix, invProj)) return;

      // Position exacte du centre du globe (0, 0, 0) dans le repère caméra MapLibre
      const mvp = options.modelViewProjectionMatrix;
      const clipW = mvp[15];
      if (!Number.isFinite(clipW) || Math.abs(clipW) < 1e-9) return;
      const ndcX = mvp[12] / clipW;
      const ndcY = mvp[13] / clipW;
      const ndcZ = mvp[14] / clipW;

      const vx = invProj[0] * ndcX + invProj[4] * ndcY + invProj[8] * ndcZ + invProj[12];
      const vy = invProj[1] * ndcX + invProj[5] * ndcY + invProj[9] * ndcZ + invProj[13];
      const vz = invProj[2] * ndcX + invProj[6] * ndcY + invProj[10] * ndcZ + invProj[14];
      const vw = invProj[3] * ndcX + invProj[7] * ndcY + invProj[11] * ndcZ + invProj[15];
      if (!Number.isFinite(vw) || Math.abs(vw) < 1e-9) return;

      const gx = vx / vw;
      const gy = vy / vw;
      const gz = vz / vw;

      const worldSize = 512 * Math.pow(2, zoom);
      const centerLatRad = (mapInstance.getCenter().lat * Math.PI) / 180;
      const cosLat = Math.max(1e-4, Math.cos(centerLatRad));
      const globeRadius = worldSize / (2 * Math.PI) / cosLat;

      if (typeof WebGL2RenderingContext !== "undefined" && gl instanceof WebGL2RenderingContext) {
        gl.bindVertexArray(null);
      }

      gl.useProgram(program);
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

      gl.uniformMatrix4fv(uInvProjLoc, false, invProj);
      gl.uniform3f(uGlobePosLoc, gx, gy, gz);
      gl.uniform1f(uGlobeRadiusLoc, globeRadius);
      gl.uniform1f(uBlendLoc, blend);
      gl.uniform1f(uInnerStrengthLoc, satelliteMode ? 0.52 : 1.0);

      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
      gl.enableVertexAttribArray(aPosLoc);
      gl.vertexAttribPointer(aPosLoc, 2, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.disableVertexAttribArray(aPosLoc);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    },

    onRemove(_map: MapLibreMap, gl: WebGLRenderingContext | WebGL2RenderingContext) {
      if (program) gl.deleteProgram(program);
      if (quadBuffer) gl.deleteBuffer(quadBuffer);
      program = null;
      quadBuffer = null;
      mapInstance = null;
    },
  };
}
