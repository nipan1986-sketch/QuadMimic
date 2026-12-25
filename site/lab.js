import {
  createIcons,
  createElement,
  ArrowUpRight,
  Github,
  Notebook,
  Footprints,
  ArrowUpFromLine,
  RotateCcw,
  ChevronsDown,
  Hand,
  Orbit,
  Maximize,
  Minimize,
  Pause,
  Play,
  Repeat,
  Film,
  Copy,
  Check,
} from 'lucide'
import { createScene } from './scene.js'
import data from './poses.json'

const $ = (selector) => document.querySelector(selector)
const all = (selector) => [...document.querySelectorAll(selector)]
createIcons({
  icons: {
    ArrowUpRight,
    Github,
    Notebook,
    Footprints,
    ArrowUpFromLine,
    RotateCcw,
    ChevronsDown,
    Hand,
    Orbit,
    Maximize,
    Pause,
    Repeat,
    Film,
    Copy,
  },
})
function icon(button, svg, title) {
  button.title = title
  button.setAttribute('aria-label', title)
  button.replaceChildren(createElement(svg))
}

$('#copy').onclick = async function () {
  const code = $('code')
  try {
    await navigator.clipboard.writeText(code.textContent)
    icon(this, Check, 'Copied')
    setTimeout(() => icon(this, Copy, 'Copy commands'), 1600)
  } catch {
    const range = document.createRange()
    range.selectNodeContents(code)
    getSelection().removeAllRanges()
    getSelection().addRange(range)
    this.title = 'Commands selected'
  }
}
const links = all('nav a')
function activeLink() {
  const atEnd = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 3
  const match = atEnd
    ? links.at(-1)
    : links.filter((a) => $(a.hash).getBoundingClientRect().top < 120).at(-1)
  links.forEach((a) => a.classList.toggle('active', a === (match || links[0])))
}
window.addEventListener('scroll', activeLink, { passive: true })
activeLink()

function fallback() {
  document.body.classList.remove('expanded')
  all('.interactive').forEach((el) => (el.style.display = 'none'))
  $('#fallback').hidden = false
}
function start() {
  const viewer = $('#viewer'),
    canvas = $('#world'),
    seek = $('#timeline')
  const lab = createScene(canvas, data.profiles)
  const labels = all('#labels>div')
  const single = matchMedia('(max-width:560px)')
  const reduce = matchMedia('(prefers-reduced-motion:reduce)').matches
  const motions = {
    walk: ['routine', 0, 124],
    jump: ['jump', 0, 214],
    recover: ['recover_left', 0, 244],
    crouch: ['routine', 125, 347],
    paw: ['routine', 348, 569],
  }
  let focused = 0,
    playing = !reduce,
    looping = true,
    visible = true,
    frame = 0
  let key,
    first,
    last,
    previous,
    raf = 0,
    lastDrawn = -1

  function draw() {
    const local = Math.min(last - first, Math.floor(frame))
    lab.draw(key, first + local, single.matches ? focused : null)
    lastDrawn = local
    seek.value = local
    seek.style.setProperty('--fill', (100 * local) / (last - first) + '%')
    $('#elapsed').textContent = (local / data.hz).toFixed(2) + 's'
    labels.forEach((label, i) => {
      const z = data.profiles[i].clips[key][first + local][2] / 10000
      label.lastElementChild.textContent = (single.matches ? '' : 'Base ') + z.toFixed(3) + ' m'
    })
  }
  function tick(t) {
    raf = 0
    if (!visible || !playing) return
    if (previous !== undefined)
      frame += (Math.min(200, t - previous) * data.hz * Number($('#speed').value)) / 1000
    previous = t
    if (frame >= last - first + 1) {
      if (looping) frame %= last - first + 1
      else {
        frame = last - first
        setPlaying(false)
      }
    }
    if (Math.floor(frame) !== lastDrawn) draw()
    if (playing) raf = requestAnimationFrame(tick)
  }
  function setPlaying(value) {
    playing = value
    previous = undefined
    icon($('#play'), playing ? Pause : Play, playing ? 'Pause' : 'Play')
    if (playing && visible && !raf) raf = requestAnimationFrame(tick)
  }
  function resize() {
    viewer.toggleAttribute('data-single', single.matches)
    labels.forEach((label, i) => {
      label.classList.toggle('selected', i === focused)
      if (single.matches) {
        label.tabIndex = 0
        label.setAttribute('role', 'button')
        label.setAttribute('aria-label', 'View ' + label.firstElementChild.textContent)
        label.setAttribute('aria-pressed', i === focused)
      } else
        for (const name of ['role', 'tabindex', 'aria-pressed', 'aria-label'])
          label.removeAttribute(name)
    })
    lab.resize(single.matches)
    draw()
  }
  function select(name) {
    all('#skills button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.skill === name))
    ;[key, first, last] = motions[name]
    seek.max = last - first
    $('#duration').textContent = ((last - first) / data.hz).toFixed(2) + 's'
    frame = reduce ? { jump: 104, recover: 35, walk: 20, crouch: 100, paw: 95 }[name] : 0
    resize()
    setPlaying(!reduce)
  }
  all('#skills button').forEach((b) => (b.onclick = () => select(b.dataset.skill)))
  labels.forEach((label, i) => {
    label.onclick = () => {
      if (single.matches) {
        focused = i
        resize()
      }
    }
    label.onkeydown = (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault()
        label.click()
      }
    }
  })
  $('#play').onclick = () => {
    if (!playing && frame >= last - first) frame = 0
    setPlaying(!playing)
  }
  $('#restart').onclick = () => {
    frame = 0
    draw()
    setPlaying(true)
  }
  $('#loop').onclick = () => $('#loop').setAttribute('aria-pressed', (looping = !looping))
  seek.oninput = () => {
    setPlaying(false)
    frame = Number(seek.value)
    draw()
  }
  $('#camera').onclick = () => {
    lab.reset()
    draw()
  }
  $('#expand').onclick = () => {
    const expanded = document.body.classList.toggle('expanded')
    icon(
      $('#expand'),
      expanded ? Minimize : Maximize,
      expanded ? 'Exit expanded view' : 'Expand view',
    )
    resize()
  }
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && document.body.classList.contains('expanded')) $('#expand').click()
  })
  canvas.onkeydown = (e) => {
    const dir = { ArrowLeft: [-10, 0], ArrowRight: [10, 0], ArrowUp: [0, 10], ArrowDown: [0, -10] }[
      e.key
    ]
    if (dir) {
      e.preventDefault()
      lab.orbit(...dir)
      draw()
    }
  }
  let pointer
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId)
    pointer = [e.clientX, e.clientY]
  }
  canvas.onpointermove = (e) => {
    if (pointer && canvas.hasPointerCapture(e.pointerId)) {
      lab.orbit(e.clientX - pointer[0], e.clientY - pointer[1])
      pointer = [e.clientX, e.clientY]
      draw()
    }
  }
  canvas.onpointerup = (e) => canvas.releasePointerCapture(e.pointerId)
  const observer = new ResizeObserver(resize)
  observer.observe($('#stage'))
  canvas.addEventListener('webglcontextlost', () => {
    observer.disconnect()
    setPlaying(false)
    fallback()
  })
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting
    previous = undefined
    if (playing && visible && !raf) raf = requestAnimationFrame(tick)
  }).observe(viewer)
  select('jump')
}
try {
  start()
} catch (error) {
  console.warn('Falling back to film', error)
  fallback()
}
