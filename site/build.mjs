import { build } from 'esbuild'
import { readFile, mkdir, writeFile, copyFile } from 'node:fs/promises'

const read = (path) => readFile(path, 'utf8')
const bundle = await build({
  entryPoints: ['lab.js'],
  bundle: true,
  minify: true,
  write: false,
  target: 'es2020',
  legalComments: 'inline',
})
const font = await readFile(
  'node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2',
)
const online = process.argv.includes('--online')
const out = online ? 'pages' : 'dist'
const media = 'https://raw.githubusercontent.com/nipan1986-sketch/QuadMimic/v0.2.0/media/quadmimic-agility'
let html = await read('index.html')
if (online) {
  html = html.replace('https://nipan1986-sketch.github.io/QuadMimic/preview.png', media+'.png')
    .replaceAll('preview.png',media+'.png').replaceAll('replay.mp4',media+'.mp4')
}
function render(css, js) {
  return html
    .replace('/* styles */', () => css)
    .replace('/* lab */', () => js.replaceAll('</script', '<\\/script'))
}
const css = (await read('style.css')).replace(
  'INTER_URL',
  'data:font/woff2;base64,' + font.toString('base64'),
)
await mkdir(out, { recursive: true })
await writeFile(out+'/index.html', render(css, bundle.outputFiles[0].text))
await writeFile(out+'/.nojekyll', '')
const notices = await Promise.all(
  ['three', 'lucide', '@fontsource-variable/inter'].map(
    async (name) => name + '\n' + (await read('node_modules/' + name + '/LICENSE')),
  ),
)
await writeFile(out+'/credits.txt', notices.join('\n\n'))
if (!online) {
  await copyFile('../media/quadmimic-agility.png', 'dist/preview.png')
  await copyFile('../media/quadmimic-agility.mp4', 'dist/replay.mp4')
}
