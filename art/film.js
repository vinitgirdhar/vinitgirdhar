// Draws a scene made by film.py and posts the finished frames back to it.
//
// Every frame is the average of many quick passes. Each pass moves the sample point inside the pixel, the moment
// inside the shutter and the lamp inside its glow, so smooth edges, motion blur and soft shadows come for free.
const FLOATS = 32  // per instance: two 3x4 matrices (this frame, the next), colour + light given off, material

const SHARED = `#version 300 es
precision highp float; precision highp sampler2DShadow;
uniform mat4 lens, lamp; uniform float moment, flip;`
const VERTEX = SHARED + `
layout(location=0) in vec3 at; layout(location=1) in vec3 normal;
layout(location=2) in vec4 a0; layout(location=3) in vec4 a1; layout(location=4) in vec4 a2;
layout(location=5) in vec4 b0; layout(location=6) in vec4 b1; layout(location=7) in vec4 b2;
layout(location=8) in vec4 paint; layout(location=9) in vec4 stuff;
out vec3 world, facing; flat out vec4 hue, kind;
void main() {
  vec4 p = vec4(at, 1);
  vec4 r0 = mix(a0, b0, moment), r1 = mix(a1, b1, moment), r2 = mix(a2, b2, moment);
  world = vec3(dot(r0, p), dot(r1, p), dot(r2, p));
  // the cofactors, so that stretched shapes keep honest normals
  facing = vec3(dot(cross(r1.xyz, r2.xyz), normal), dot(cross(r2.xyz, r0.xyz), normal), dot(cross(r0.xyz, r1.xyz), normal));
  hue = paint; kind = stuff;
  gl_Position = lens * vec4(world.x, world.y * flip, world.z, 1);
}`
const DEPTH = SHARED + `
flat in vec4 kind;
void main() { if (kind.y < .5) discard; }`
const SHADE = SHARED + `
in vec3 world, facing; flat in vec4 hue, kind; out vec4 result;
uniform vec3 toLamp, eye, haze, glow; uniform vec2 size, smear; uniform float texel, bounce, thick, reach;
uniform sampler2DShadow shade; uniform sampler2D mirror;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
void main() {
  if (flip < 0. && world.y < .001) discard;
  vec3 n = normalize(facing), to = eye - world; float far = length(to); to /= far;
  float slope = dot(n, toLamp), lit = max(slope, 0.);
  if (lit > 0.) {
    vec4 s = lamp * vec4(world + n * reach * texel * 2.5, 1); vec3 q = s.xyz * .5 + .5;
    if (all(greaterThan(q, vec3(0))) && all(lessThan(q, vec3(1)))) {
      q.z -= .0003; float open = 0.;
      for (int i = 0; i < 4; i++) open += texture(shade, vec3(q.xy + texel * (vec2(i & 1, i >> 1) - .5) * 1.5, q.z));
      lit *= open * .25;
    }
  }
  vec3 c = hue.rgb * (bounce * (.75 + .25 * n.y) + glow * lit);
  float shine = kind.x;
  if (shine > 0. && lit > 0.) c += glow * shine * pow(max(dot(n, normalize(toLamp + to)), 0.), 60.) * lit * 3.;
  if (kind.w > .5) {  // a far building: some of its windows are lit
    vec2 cell = vec2(atan(world.x, world.z) * 90., world.y / 5.); vec2 in_ = abs(fract(cell) - .5);
    if (flip > 0. && world.y > 3. && hash(floor(cell)) > .8 && in_.x < .24 && in_.y < .2) c += vec3(hue.a);
  } else c += hue.rgb * hue.a;
  if (shine < 0. && flip > 0.) {  // wet ground
    vec2 uv = gl_FragCoord.xy / size + smear * (.15 + 3. / (far + 3.)) * vec2(.35, 1.);
    c += texture(mirror, uv).rgb * -shine * (.12 + .88 * pow(1. - max(dot(n, to), 0.), 4.));
  }
  c = mix(haze, c, kind.z > .5 ? exp(-pow(far * thick, 2.)) : 1.);
  result = vec4(c, 1);
}`
const SCREEN = `#version 300 es
precision highp float; out vec2 uv; void main() { uv = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.; gl_Position = vec4(uv * 2. - 1., 0, 1); }`
const ADD = `#version 300 es
precision highp float; in vec2 uv; out vec4 result; uniform sampler2D one; uniform float share;
void main() { result = vec4(min(texture(one, uv).rgb, vec3(12)) * share, share); }`
const BLUR = `#version 300 es
precision highp float; in vec2 uv; out vec4 result; uniform sampler2D one; uniform vec2 along; uniform float keep;
void main() { vec3 s = vec3(0); float w = 0.;
  for (int i = -12; i <= 12; i++) { float k = exp(-float(i * i) / 50.); s += max(texture(one, uv + along * float(i)).rgb - keep, 0.) * k; w += k; }
  result = vec4(s / w, 1); }`
const FINISH = `#version 300 es
precision highp float; in vec2 uv; out vec4 result; uniform sampler2D one, soft, wide; uniform vec3 page; uniform vec2 size; uniform float cut, bloom;
float code(float c) { return c <= .0031308 ? c * 12.92 : 1.055 * pow(c, 1. / 2.4) - .055; }
void main() {
  vec3 c = texture(one, uv).rgb + bloom * (texture(soft, uv).rgb * .6 + texture(wide, uv).rgb * .5);
  c = min(c, 1.); c = vec3(code(c.r), code(c.g), code(c.b));
  if (cut > 0.) { vec2 d = min(uv, 1. - uv) * size; c = mix(page, c, clamp((d.x + d.y - cut) * .7071 + .5, 0., 1.)); }
  result = vec4(c, 1); }`
const PACKER = `onmessage = async ({ data: map }) => {
  const c = new OffscreenCanvas(map.width, map.height); c.getContext("bitmaprenderer").transferFromImageBitmap(map); postMessage(await c.convertToBlob()) }`

const gl = document.querySelector("canvas").getContext("webgl2", { powerPreference: "high-performance", antialias: false, preserveDrawingBuffer: true })
if (!gl.getExtension("EXT_color_buffer_float") || !gl.getExtension("OES_texture_float_linear")) throw Error("this graphics chip cannot add up light")

function program(vertex, fragment) {
  const p = gl.createProgram()
  for (const [kind, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const s = gl.createShader(kind); gl.shaderSource(s, source); gl.compileShader(s)
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s))
    gl.attachShader(p, s)
  }
  gl.linkProgram(p)
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p))
  const at = {}
  for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; at[n] = gl.getUniformLocation(p, n) }
  return { p, at }
}
function target(w, h, format = gl.RGBA16F, depth = true) {
  const tex = gl.createTexture(), f = gl.createFramebuffer()
  gl.bindTexture(gl.TEXTURE_2D, tex); gl.texStorage2D(gl.TEXTURE_2D, 1, format, w, h)
  for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.LINEAR)
  for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE)
  gl.bindFramebuffer(gl.FRAMEBUFFER, f)
  if (format === gl.DEPTH_COMPONENT32F) {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, tex, 0)
  } else {
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0)
    if (depth) { const r = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, r); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT32F, w, h); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, r) }
  }
  return { tex, f, w, h }
}
const into = (t) => { gl.bindFramebuffer(gl.FRAMEBUFFER, t ? t.f : null); gl.viewport(0, 0, t ? t.w : gl.canvas.width, t ? t.h : gl.canvas.height) }
const feed = (unit, t) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t.tex) }
const blend3 = (a, b, k) => a.map((v, i) => v + (b[i] - v) * k)
const unit3 = (v) => { const l = Math.hypot(...v); return v.map((x) => x / l) }
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

async function film() {
  const blob = await (await fetch("scene")).arrayBuffer(), view = new DataView(blob), length = view.getUint32(0, true)
  const s = JSON.parse(new TextDecoder().decode(new Uint8Array(blob, 4, length))), base = 4 + length + (4 - (length % 4)) % 4
  const floats = ([at, count]) => new Float32Array(blob, base + at * 4, count)
  const { width: W, height: H, passes } = s
  gl.canvas.width = W; gl.canvas.height = H

  const draw = program(VERTEX, SHADE), cast = program(VERTEX, DEPTH), add = program(SCREEN, ADD), blur = program(SCREEN, BLUR), finish = program(SCREEN, FINISH)
  const SHADOW = 2048, one = target(W, H), sum = target(W, H, gl.RGBA32F, false), mirror = target(W >> 1, H >> 1), dark = target(SHADOW, SHADOW, gl.DEPTH_COMPONENT32F)
  const q = [W >> 2, H >> 2], small = [0, 1, 2, 3].map(() => target(...q, gl.RGBA16F, false)), nothing = gl.createVertexArray()

  const groups = s.groups.map((g) => {
    const vao = gl.createVertexArray(), shape = floats(g.shape), buffer = gl.createBuffer()
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, shape, gl.STATIC_DRAW)
    for (const k of [0, 1]) { gl.enableVertexAttribArray(k); gl.vertexAttribPointer(k, 3, gl.FLOAT, false, 24, k * 12) }
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, g.parts.length * FLOATS * 4, gl.DYNAMIC_DRAW)
    for (let k = 0; k < 8; k++) { gl.enableVertexAttribArray(k + 2); gl.vertexAttribPointer(k + 2, 4, gl.FLOAT, false, FLOATS * 4, k * 16); gl.vertexAttribDivisor(k + 2, 1) }
    return { vao, buffer, count: shape.length / 6, still: g.parts.every((p) => p.pose[1] === 12 && !p.show), data: new Float32Array(g.parts.length * FLOATS),
      parts: g.parts.map((p) => ({ ...p, pose: floats(p.pose), show: p.show && floats(p.show) })) }
  })
  const camera = floats(s.camera), lamps = floats(s.lamps)  // per frame 20 floats; per pass 3 + 3

  function load(frame) {
    for (const g of groups) {
      if (g.still && g.ready) continue
      let n = 0
      for (const p of g.parts) {
        if (p.show && !p.show[frame]) continue
        const moving = p.pose.length > 12, a = moving ? frame * 12 : 0
        g.data.set(p.pose.subarray(a, a + 12), n * FLOATS); g.data.set(p.pose.subarray(moving ? a + 12 : 0, (moving ? a + 12 : 0) + 12), n * FLOATS + 12)
        g.data.set(p.paint, n * FLOATS + 24); g.data.set(p.stuff, n * FLOATS + 28); n++
      }
      g.live = n; g.ready = true
      gl.bindBuffer(gl.ARRAY_BUFFER, g.buffer); gl.bufferSubData(gl.ARRAY_BUFFER, 0, g.data, 0, n * FLOATS)
    }
  }
  const all = () => { for (const g of groups) if (g.live) { gl.bindVertexArray(g.vao); gl.drawArraysInstanced(gl.TRIANGLES, 0, g.count, g.live) } }
  const cover = () => { gl.bindVertexArray(nothing); gl.drawArrays(gl.TRIANGLES, 0, 3) }

  function shoot(frame) {
    load(frame)
    into(sum); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT)
    for (let i = 0; i < passes; i++) {
      const moment = ((i * 0.61803 + 0.5) % 1) * s.shutter, c = Array.from(camera.subarray(frame * 20, frame * 20 + 20)), d = camera.subarray(frame * 20 + 20, frame * 20 + 40)
      for (let k = 0; k < 20; k++) c[k] += (d[k] - c[k]) * moment
      const eye = c.slice(0, 3), ahead = unit3(c.slice(9, 12)), right = unit3(cross3(ahead, c.slice(6, 9))), up = cross3(right, ahead), f = c[12]
      // a tent filter one and a bit pixels wide
      const tent = (u) => (u < 0.5 ? Math.sqrt(2 * u) - 1 : 1 - Math.sqrt(2 - 2 * u)) * 0.8
      const jx = tent((i * 0.7548777 + 0.5) % 1) + c[13] - W / 2, jy = tent((i * 0.5698403 + 0.5) % 1) + c[14] - H / 2
      const near = s.near, far = 1500, A = (far + near) / (far - near), B = (-2 * far * near) / (far - near)
      const rows = [0, 1, 2].map((k) => [(2 * f / W) * right[k] + (2 * jx / W) * ahead[k], (2 * f / H) * up[k] - (2 * jy / H) * ahead[k], A * ahead[k], ahead[k]])
      const e = [0, 1, 2, 3].map((r) => -(rows[0][r] * eye[0] + rows[1][r] * eye[1] + rows[2][r] * eye[2]))
      const lens = [...rows[0], ...rows[1], ...rows[2], e[0], e[1], e[2] + B, e[3]]
      // the lamp of this pass looks at the middle of the action
      const to = Array.from(lamps.subarray(i * 6, i * 6 + 3)), glow = lamps.subarray(i * 6 + 3, i * 6 + 6), mid = c.slice(15, 18), r = c[18]
      const lx = unit3(cross3(Math.abs(to[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0], to)), ly = cross3(to, lx)
      const lamp = []
      for (let k = 0; k < 3; k++) lamp.push(lx[k] / r, ly[k] / r, -to[k] / (4 * r), 0)
      lamp.push(-dot3(lx, mid) / r, -dot3(ly, mid) / r, dot3(to, mid) / (4 * r), 1)

      gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND)
      into(dark); gl.clear(gl.DEPTH_BUFFER_BIT); gl.useProgram(cast.p)
      gl.uniformMatrix4fv(cast.at.lens, false, lamp); gl.uniform1f(cast.at.moment, moment); gl.uniform1f(cast.at.flip, 1)
      all()

      gl.useProgram(draw.p); const u = draw.at
      gl.uniformMatrix4fv(u.lens, false, lens); gl.uniformMatrix4fv(u.lamp, false, lamp); gl.uniform1f(u.moment, moment)
      gl.uniform3fv(u.toLamp, to); gl.uniform3fv(u.eye, eye); gl.uniform3fv(u.glow, glow); gl.uniform3fv(u.haze, s.haze)
      gl.uniform2f(u.size, W, H); gl.uniform1f(u.texel, 1 / SHADOW); gl.uniform1f(u.bounce, s.bounce); gl.uniform1f(u.thick, s.thick); gl.uniform1f(u.reach, 2 * r)
      const g1 = (i * 0.8191725 + 0.25) % 1, g2 = (i * 0.6710436 + 0.75) % 1, spread = Math.sqrt(-2 * Math.log(1 - g1 * 0.98)) * s.rough
      gl.uniform2f(u.smear, spread * Math.cos(6.2832 * g2), spread * Math.sin(6.2832 * g2))
      gl.uniform1i(u.shade, 0); gl.uniform1i(u.mirror, 1); feed(0, dark)
      gl.clearColor(...s.haze, 1)
      if (s.wet) {
        feed(1, small[3]); into(mirror); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.uniform1f(u.flip, -1); all()
      }
      feed(1, mirror); if (!s.wet) feed(1, small[3])
      into(one); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.uniform1f(u.flip, 1); all()

      gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE)
      into(sum); gl.useProgram(add.p); feed(0, one); gl.uniform1i(add.at.one, 0); gl.uniform1f(add.at.share, 1 / passes); cover()
    }
    gl.disable(gl.BLEND); gl.useProgram(blur.p); gl.uniform1i(blur.at.one, 0)
    const sweep = (from, to, x, y, keep) => { into(to); feed(0, from); gl.uniform2f(blur.at.along, x / q[0], y / q[1]); gl.uniform1f(blur.at.keep, keep); cover() }
    sweep(sum, small[0], 0.7, 0, s.keep); sweep(small[0], small[1], 0, 0.7, 0); sweep(small[1], small[0], 4, 0, 0); sweep(small[0], small[2], 0, 4, 0)
    into(null); gl.useProgram(finish.p); feed(0, sum); feed(1, small[1]); feed(2, small[2])
    gl.uniform1i(finish.at.one, 0); gl.uniform1i(finish.at.soft, 1); gl.uniform1i(finish.at.wide, 2)
    gl.uniform3fv(finish.at.page, s.page); gl.uniform2f(finish.at.size, W, H); gl.uniform1f(finish.at.cut, s.cut); gl.uniform1f(finish.at.bloom, s.bloom); cover()
  }

  // a few frames are packed and on their way out while the next is being drawn; each says which one it is
  const hands = Array.from({ length: 6 }, () => new Worker(URL.createObjectURL(new Blob([PACKER])))), busy = hands.map(() => null)
  for (const [i, frame] of s.shots.entries()) {
    const k = i % hands.length
    await busy[k]
    shoot(frame)
    if (gl.getError()) throw Error("drawing failed")
    const map = await createImageBitmap(gl.canvas)
    busy[k] = new Promise((done, fail) => { hands[k].onmessage = (e) => done(e.data); hands[k].onerror = fail; hands[k].postMessage(map, [map]) })
      .then((body) => fetch(`frame/${i}`, { method: "POST", body })).then((r) => { if (!r.ok) throw Error("nobody takes the frames any more") })
  }
  await Promise.all(busy)
  return gl.getParameter(gl.getExtension("WEBGL_debug_renderer_info").UNMASKED_RENDERER_WEBGL)
}
