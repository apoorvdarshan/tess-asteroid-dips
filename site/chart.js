const plot = document.querySelector('#plot')
const caption = document.querySelector('figcaption')
const buttons = document.querySelectorAll('.switch button')
const form = document.querySelector('#find')
const answer = form.querySelector('output')
const groups = { original: 'original group', heldout: 'held-out group', planet: 'known planets' }
const styles = { flagged: ['#c2460e', 'Flagged'], track: ['#007865', 'Moving light, not flagged'], none: ['#8b98a6', 'No moving light'] }
let stars = [], flagged = new Map(), sample = 'original', chosen = null

const kind = d => d.strict ? 'flagged' : d.track ? 'track' : 'none'

function draw() {
  const compact = plot.clientWidth < 540
  const w = compact ? 460 : 840, h = compact ? 340 : 480
  const left = compact ? 52 : 70, top = 44, bottom = h - 74
  const x = v => left + v / 90 * (w - left - 14)
  const y = v => top + (1.6 - Math.min(1.6, Math.max(-.6, v))) / 2.2 * (bottom - top)
  const dips = stars.filter(d => d.sample === sample && d.dip && Number.isFinite(d.fixed))
  const all = stars.filter(d => d.sample === sample)
  plot.replaceChildren()
  plot.setAttribute('viewBox', `0 0 ${w} ${h}`)
  plot.setAttribute('aria-label', `${all.filter(d => d.strict).length} of ${all.length} dips flagged in the ${groups[sample]}, plotted by distance from the plane of the solar system.`)
  function add(tag, attrs, label) {
    const el = document.createElementNS(plot.namespaceURI, tag)
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value)
    if (label) el.textContent = label
    plot.append(el)
    return el
  }
  const font = { 'font-size': compact ? 15 : 19, fill: '#10182a' }
  add('text', { x: 0, y: 20, ...font }, 'Share of the dip left with other sky pixels')
  add('rect', { x: left, y: y(.35), width: w - left - 14, height: y(-.35) - y(.35), fill: '#fdf0e9' })
  for (const v of [-.5, 0, .5, 1, 1.5]) {
    add('line', { x1: left, x2: w - 14, y1: y(v), y2: y(v), stroke: v === 0 ? '#647184' : '#d5dae0' })
    add('text', { x: left - 8, y: y(v) + 6, 'text-anchor': 'end', ...font }, `${Math.round(v * 100)}%`)
  }
  for (const v of [0, 30, 60, 90]) add('text', { x: x(v), y: bottom + 27, 'text-anchor': v === 90 ? 'end' : 'middle', ...font }, `${v}°`)
  add('text', { x: (left + w - 14) / 2, y: h - 16, 'text-anchor': 'middle', ...font }, 'Angle from the ecliptic plane')
  for (const d of [...dips].sort((a, b) => a.strict - b.strict)) {
    const on = d === chosen
    const dot = add('circle', { cx: x(d.lat), cy: y(d.fixed / d.sap), r: on ? 9 : compact ? 3.6 : 5, fill: styles[kind(d)][0], 'fill-opacity': on ? 1 : .8, stroke: on ? '#080d1e' : 'none', 'stroke-width': 2.5 })
    const title = document.createElementNS(plot.namespaceURI, 'title')
    title.textContent = `TIC ${d.tic}: ${Math.round(100 * d.fixed / d.sap)}% of the dip left`
    dot.append(title)
    dot.addEventListener('click', () => show(d))
  }
  caption.replaceChildren()
  for (const [key, [color, label]] of Object.entries(styles)) {
    const item = document.createElement('span')
    item.textContent = `${label} (${all.filter(d => kind(d) === key).length})`
    item.style.setProperty('--dot', color)
    caption.append(item)
  }
}

function describe(d) {
  const where = groups[d.sample]
  if (d.strict) {
    const f = flagged.get(d.id)
    return `TIC ${d.tic} (${where}): flagged. A ${(d.sap / 1e4).toFixed(2)}% dip fades when the sky is measured elsewhere, as ${f.object.replace(/ \(.*/, '')} passes. A planet is not ruled out.`
  }
  if (!d.dip) return `TIC ${d.tic} (${where}): no clear dip in this data.`
  if (d.track) return `TIC ${d.tic} (${where}): a moving light passed, but the dip did not meet every condition. Not flagged.`
  return `TIC ${d.tic} (${where}): not flagged. No moving light found. This does not confirm a planet.`
}

function show(d) {
  chosen = d
  if (d.sample !== sample) select(d.sample)
  answer.textContent = describe(d)
  draw()
}

function select(name) {
  sample = name
  buttons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.sample === name)))
  if (chosen && chosen.sample !== name) { chosen = null; answer.textContent = '' }
  draw()
}

function read(text) {
  const [head, ...rows] = text.trim().split(/\r?\n/)
  const keys = head.split(',')
  return rows.map(r => { const v = r.split(','); return Object.fromEntries(keys.map((k, i) => [k, v[i]])) })
}

async function load() {
  const [a, b] = await Promise.all(['results/stars.csv', 'results/flagged.csv'].map(async u => {
    const r = await fetch(u)
    if (!r.ok) throw new Error(`Data unavailable: ${r.status}`)
    return read(await r.text())
  }))
  stars = a.map(d => ({ ...d, lat: +d.lat, sap: +d.sap, fixed: d.fixed === '' ? NaN : +d.fixed, dip: d.dip === 'True', track: d.track === 'True', strict: d.strict === 'True' }))
  if (stars.length < 400) throw new Error('Incomplete data')
  flagged = new Map(b.map(d => [d.ctoi, d]))
  plot.removeAttribute('hidden')
  document.querySelector('#fallback').hidden = true
  document.querySelector('.switch').hidden = false
  form.hidden = false
  draw()
  buttons.forEach(b => b.addEventListener('click', () => select(b.dataset.sample)))
  window.addEventListener('resize', draw)
  form.addEventListener('submit', event => {
    event.preventDefault()
    const tic = form.querySelector('input').value.replace(/\D/g, '')
    if (!tic) return
    const hits = stars.filter(d => d.tic === tic)
    if (!hits.length) { answer.textContent = `TIC ${tic} is not among the stars tested here.`; return }
    show(hits.find(d => d.strict) || hits[0])
  })
}

async function visits() {
  if (location.origin !== 'https://tess-asteroid-dips.apoorvdarshan.com') return
  const key = 'tess-asteroid-dips:visit'
  const day = new Date().toISOString().slice(0, 10)
  let method = 'GET'
  try { if (localStorage.getItem(key) !== day) method = 'POST' } catch { /* read only */ }
  const response = await fetch('https://visits.apoorvdarshan.com/v1/tess-asteroid-dips', { method, credentials: 'omit' })
  if (!response.ok) return
  const { visits } = await response.json()
  if (!Number.isSafeInteger(visits) || visits < 0) return
  document.querySelector('#visits').textContent = `Visits: ${visits.toLocaleString()}`
  if (method === 'POST') localStorage.setItem(key, day)
}
load().catch(error => console.warn('Using the paper figure.', error))
visits().catch(() => console.warn('Visit counter unavailable.'))
