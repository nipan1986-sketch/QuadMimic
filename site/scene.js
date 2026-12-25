import * as T from 'three'
import { robot } from './robots.js'

function contactMap() {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 128
  const ctx = canvas.getContext('2d')
  const gradient = ctx.createRadialGradient(64, 64, 0, 64, 64, 64)
  gradient.addColorStop(0, 'rgba(12,22,39,1)')
  gradient.addColorStop(0.55, 'rgba(22,30,53,.3)')
  gradient.addColorStop(1, 'rgba(22,30,53,0)')
  ctx.fillStyle = gradient
  ctx.fillRect(0, 0, 128, 128)
  return new T.CanvasTexture(canvas)
}

export function createScene(canvas, profiles) {
  const renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true })
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio))
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = T.PCFSoftShadowMap
  const scene = new T.Scene()
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.05, 24)
  camera.up.set(0, 0, 1)
  const sun = new T.DirectionalLight(0xfff8ef, 2.5)
  sun.position.set(2, -2, 4)
  sun.castShadow = true
  sun.shadow.mapSize.set(1536, 1536)
  Object.assign(sun.shadow.camera, { top: 2, bottom: -2, left: -2.4, right: 2.4, near: 1, far: 10 })
  sun.shadow.normalBias = 0.005
  const rim = new T.DirectionalLight(0xdee8ff, 2)
  rim.position.set(-3, 2, 1.5)
  const hemi = new T.HemisphereLight(0xf6faff, 0xe3ebff, 1.8)
  hemi.position.set(0, 0, 2)
  scene.add(sun, rim, hemi)
  const ground = new T.Mesh(new T.PlaneGeometry(60, 60), new T.ShadowMaterial({ opacity: 0.145 }))
  ground.material.depthWrite = false
  ground.receiveShadow = true
  const grid = new T.Mesh(
    ground.geometry,
    new T.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: { offset: { value: new T.Vector2() }, height: { value: 1 } },
      vertexShader: `varying vec2 xy;void main(){
      xy=position.xy;
      gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
    }`,
      fragmentShader: `varying vec2 xy;uniform vec2 offset;uniform float height;
    void main(){
      vec2 p=(xy+offset)*5.;
      vec2 d=abs(fract(p-.5)-.5)/fwidth(p);
      float k=1.-min(min(d.x,d.y),1.);
      float y=gl_FragCoord.y/height;
      float a=smoothstep(0.,.19,y)*(1.-smoothstep(.18,.73,y));
      gl_FragColor=vec4(.41,.50,.63,(.065+.21*k)*a);
    }`,
    }),
  )
  scene.add(grid, ground)
  grid.renderOrder = -1
  const texture = contactMap()
  function shadow(length, width) {
    const shadow = new T.Mesh(
      new T.PlaneGeometry(length, width),
      new T.MeshBasicMaterial({
        map: texture,
        depthWrite: false,
        transparent: true,
      }),
    )
    scene.add(shadow)
    return shadow
  }
  const models = profiles.map((profile, id) => {
    const model = robot(profile, id)
    scene.add(model.root)
    return {
      ...model,
      ambient: shadow(0.95, 0.54),
      spots: model.feet.map(() => shadow(0.16, 0.11)),
    }
  })
  let width, height, span, spacing, yaw, pitch
  function reset() {
    yaw = 0.56
    pitch = 0.265
  }
  reset()
  function resize(single) {
    width = canvas.clientWidth
    height = canvas.clientHeight
    renderer.setSize(width, height, false)
    grid.material.uniforms.height.value = canvas.height
    spacing = document.querySelector('#labels').getBoundingClientRect().width / 3
    span = Math.max(single ? 0.858 : 0.79, (single ? 0.99 / width : 1.06 / spacing) * height)
    camera.top = span / 2
    camera.bottom = -camera.top
    camera.right = (camera.top * width) / height
    camera.left = -camera.right
    camera.updateProjectionMatrix()
  }
  const point = new T.Vector3()
  function draw(key, frame, focus) {
    const cx = Math.cos(yaw),
      sy = Math.sin(yaw),
      cos = Math.cos(pitch)
    camera.position.set(5 * sy * cos, -5 * cx * cos, 0.239 + 5 * Math.sin(pitch))
    camera.lookAt(0, 0, 0.239)
    const offset = grid.material.uniforms.offset.value
    offset.set(0, 0)
    models.forEach(({ root, feet, ambient, spots, pose }, i) => {
      const visible = focus === null || focus === i
      ambient.visible = root.visible = visible
      spots.forEach((s) => (s.visible = visible))
      if (!visible) return
      const pos = focus === null ? ((i - 1) * spacing * span) / height : 0
      const q = pose(key, frame)
      // Independent body-following cameras; the shared grid follows mean travel.
      root.position.x = cx * pos
      root.position.y = sy * pos
      offset.x += q[0] / (focus === null ? 30000 : 10000)
      offset.y += q[1] / (focus === null ? 30000 : 10000)
      ambient.position.set(root.position.x, root.position.y, 0.0001)
      ambient.rotation.z = root.rotation.z
      ambient.material.opacity = 0.13 + Math.max(0, 0.32 - root.position.z) * 0.58
      feet.forEach((foot, j) => {
        foot.getWorldPosition(point)
        spots[j].position.set(point.x, point.y, 0.0002)
        spots[j].material.opacity = 0.65 * Math.max(0, 1 - point.z / 0.135)
      })
    })
    renderer.render(scene, camera)
  }
  return {
    draw,
    reset,
    resize,
    orbit(dx, dy) {
      yaw -= dx * 0.009
      pitch = T.MathUtils.clamp(pitch + dy * 0.007, 0.1, 1.34)
    },
  }
}
