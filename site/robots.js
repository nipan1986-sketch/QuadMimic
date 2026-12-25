import * as T from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js'

// Original schematic shells. Link pivots come from the measured replay's model.
const trim = 0x1c2430,
  tire = 0x10151d,
  silver = 0x9ba5b4,
  white = 0xe5eaf1
const paint = new T.MeshStandardMaterial({ vertexColors: true, roughness: 0.46, metalness: 0.21 })
function link(parent, x = 0, y = 0, z = 0) {
  const g = new T.Group()
  parent.add(g)
  g.position.set(x, y, z)
  return g
}

// One draw call per rigid part, including its bearings and fasteners.
function shell(group) {
  const pieces = []
  function add(geometry, color, x, y, z, rx = 0, ry = 0) {
    const g = geometry.index ? geometry.toNonIndexed() : geometry
    const rgb = new T.Color(color)
    const a = new Float32Array(g.attributes.position.count * 3)
    for (let i = 0; i < a.length; i += 3) rgb.toArray(a, i)
    g.setAttribute('color', new T.BufferAttribute(a, 3))
    g.rotateX(rx).rotateY(ry).translate(x, y, z)
    pieces.push(g)
  }
  return {
    box(x, y, z, dx, dy, dz, c, r = 0.004, tilt = 0) {
      add(new RoundedBoxGeometry(dx, dy, dz, 1, r), c, x, y, z, 0, tilt)
    },
    ring(x, y, z, r, h, c, axis = 'y') {
      add(
        new T.CylinderGeometry(r, r, h, 24),
        c,
        x,
        y,
        z,
        axis === 'y' ? 0 : Math.PI / 2,
        axis === 'x' ? Math.PI / 2 : 0,
      )
    },
    ball(x, y, z, r, c) {
      add(new T.SphereGeometry(r, 20, 12), c, x, y, z)
    },
    finish() {
      const mesh = new T.Mesh(mergeGeometries(pieces), paint)
      group.add(mesh)
      mesh.castShadow = mesh.receiveShadow = true
    },
  }
}

function body(root, x, y, id, color) {
  const b = shell(root)
  const length = 2 * x + 0.1,
    front = length / 2
  const width = [0.174, 0.158, 0.202][id]
  const h = [0.134, 0.122, 0.145][id]
  const top = id === 1 ? trim : white
  b.box(0, 0, 0, length, width, h, trim, 0.038)
  b.box(-0.006, 0, 0.023, length - 0.022, width + 0.008, h - 0.03, top, 0.03)
  b.box(-0.005, 0, -0.045, length - 0.06, width - 0.008, 0.047, 0x343f4f, 0.017)
  b.box(0, 0, h / 2 + 0.01, 2 * x - 0.105, width - 0.016, 0.021, id === 1 ? 0x46505c : white, 0.01)
  b.box(-0.038, 0, h / 2 + 0.022, 0.119, 0.056, 0.006, trim)
  for (let i = 0; i < 5; i++)
    b.box(-0.08 + i * 0.018, 0, h / 2 + 0.025, 0.008, 0.045, 0.003, 0x617083)
  for (const s of [-1, 1]) {
    b.box(
      0,
      s * (width / 2 + 0.004),
      0.004,
      2 * x - 0.11,
      0.009,
      0.047,
      id === 1 ? 0x394452 : 0xc4cbd4,
      0.005,
    )
    b.box(0.01, s * (width / 2 + 0.01), 0.016, 2 * x - 0.149, 0.004, 0.009, color)
    for (let i = 0; i < 6; i++)
      b.box(
        -0.067 + i * 0.014,
        s * (width / 2 + 0.009),
        -0.007,
        0.006,
        0.005,
        0.02,
        trim,
        0.001,
        -0.24,
      )
    b.box(-front + 0.004, s * 0.041, 0.024, 0.01, 0.046, 0.016, 0xf13b2d)
    b.box(front - 0.066, s * (width / 2 - 0.021), 0.028, 0.047, 0.036, h - 0.055, color, 0.013)
  }
  const size = id === 1 ? 0.11 : 0.066
  b.box(front + 0.008, 0, 0.012, size, width - 0.02, h - 0.023, top, 0.027)
  b.box(front + size / 2 + 0.004, 0, 0.009, 0.034, width - 0.035, 0.078, tire, 0.016)
  for (const s of [-1, 1]) {
    b.ring(front + size / 2 + 0.022, s * 0.033, 0.018, 0.017, 0.006, 0x414953, 'x')
    b.ring(front + size / 2 + 0.026, s * 0.033, 0.018, 0.012, 0.007, 0x09101f, 'x')
    b.ring(front + size / 2 + 0.03, s * 0.033, 0.018, 0.006, 0.002, 0x69cfff, 'x')
  }
  b.box(front + size / 2 + 0.022, 0, -0.009, 0.004, 0.047, 0.005, 0x54f5ff)
  if (id === 1) {
    b.ball(front + 0.037, 0, -0.046, 0.042, trim)
    b.ring(front + 0.066, 0, -0.05, 0.03, 0.024, tire, 'x')
  }
  if (id === 2) {
    b.ring(x - 0.067, 0, 0.089, 0.052, 0.03, trim, 'z')
    b.ring(x - 0.067, 0, 0.105, 0.049, 0.007, color, 'z')
    b.ring(x - 0.067, 0, 0.115, 0.048, 0.013, 0x445061, 'z')
  }
  b.finish()
}

export function robot(profile, id) {
  const [x, y, w, u, l] = profile.rig
  const c = [0x165cf9, 0xfc6914, 0x00af95][id]
  const root = new T.Group()
  body(root, x, y, id, c)
  const joints = [],
    feet = []
  for (let i = 0; i < 4; i++) {
    const s = i % 2 === 0 ? 1 : -1
    const shoulder = link(root, i < 2 ? x : -x, y * s, 0)
    const hip = link(shoulder, 0, w * s, 0)
    const knee = link(hip, 0, 0, -u)
    feet.push(link(knee, 0, 0, -l))
    joints.push({ shoulder, hip, knee })
    const hub = shell(shoulder)
    hub.ring(0, s * w * 0.36, 0, 0.056, w * 0.74, trim)
    hub.ring(0, s * w * 0.54, 0, 0.058, 0.036, id === 1 ? 0x485460 : white)
    hub.ring(0, s * w * 0.74, 0, 0.053, 0.01, silver)
    hub.finish()
    const upper = shell(hip)
    upper.ring(0, 0, 0, 0.055, 0.049, c)
    upper.box(0, 0, -u * 0.38, 0.083, 0.049, u * 0.76, c, 0.02)
    upper.box(-0.009, 0, -u * 0.77, 0.056, 0.041, u * 0.47, c, 0.015, -0.18)
    upper.box(
      0.013,
      s * 0.024,
      -0.093,
      0.022,
      0.004,
      0.082,
      id === 1 ? 0x9d3608 : trim,
      0.002,
      0.11,
    )
    upper.ring(0, s * 0.024, 0, 0.042, 0.012, trim)
    upper.ring(0, s * 0.032, 0, 0.034, 0.009, 0x495566)
    upper.ring(0, s * 0.038, 0, 0.026, 0.006, trim)
    upper.ring(0, s * 0.042, 0, 0.011, 0.004, c)
    for (let k = 0; k < 6; k++)
      upper.ring(
        0.03 * Math.cos((k * Math.PI) / 3),
        s * 0.037,
        0.03 * Math.sin((k * Math.PI) / 3),
        0.0026,
        0.003,
        silver,
      )
    upper.ring(0, 0, -u, 0.034, 0.054, trim)
    upper.ring(0, s * 0.028, -u, 0.023, 0.007, silver)
    upper.ring(0, s * 0.033, -u, 0.016, 0.006, trim)
    upper.finish()
    const lower = shell(knee)
    lower.box(0.013, -s * 0.008, -l * 0.23, 0.046, 0.036, l * 0.52, 0x343e4b, 0.01, -0.29)
    lower.box(0.013, -s * 0.004, -l * 0.685, 0.029, 0.029, l * 0.62, trim, 0.009, 0.21)
    lower.box(0.019, -s * 0.002, -l * 0.6, 0.031, 0.03, 0.018, c)
    lower.ring(0, 0, -l + 0.026, 0.019, 0.042, tire, 'z')
    lower.ball(0, 0, -l, 0.026, tire)
    lower.finish()
  }
  return {
    root,
    feet,
    pose(key, frame) {
      const q = profile.clips[key][frame]
      root.position.z = q[2] / 10000
      root.quaternion.set(q[4], q[5], q[6], q[3]).normalize()
      joints.forEach(({ shoulder, hip, knee }, i) => {
        shoulder.rotation.x = q[7 + i * 3] / 10000
        hip.rotation.y = q[8 + i * 3] / 10000
        knee.rotation.y = q[9 + i * 3] / 10000
      })
      return q
    },
  }
}
