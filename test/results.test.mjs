import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const read = path => {
  const [head, ...rows] = readFileSync(path, 'utf8').trim().split(/\r?\n/)
  const keys = head.split(',')
  return rows.map(r => Object.fromEntries(r.split(',').map((v, i) => [keys[i], v])))
}
const stars = read('results/stars.csv'), flagged = read('results/flagged.csv')
const paper = readFileSync('paper/asteroids.tex', 'utf8').replace(/\s+/g, ' ')

test('per-star tables reproduce the counts in the paper', () => {
  for (const [name, k, n] of [['original', 92, 185], ['heldout', 9, 152], ['planet', 0, 157]]) {
    const all = stars.filter(s => s.sample === name)
    assert.equal(all.length, n)
    assert.equal(all.filter(s => s.strict === 'True').length, k)
    assert.equal(flagged.filter(s => s.sample === name).length, k)
  }
  const count = (name, track) => {
    const d = stars.filter(s => s.sample === name && s.dip === 'True' && s.fixed !== '' && (s.track === 'True') === track)
    return [d.filter(s => Math.abs(s.fixed) < .35 * s.sap).length, d.length]
  }
  assert.deepEqual(count('original', true), [124, 136])
  assert.deepEqual(count('original', false), [0, 43])
  assert.deepEqual(count('heldout', true), [16, 22])
  assert.deepEqual(count('heldout', false), [0, 106])
  for (const text of ['92 of 185', '9 of 152', '0 of 157', '124 of 136', '16 of 22', '0 of 106']) assert.ok(paper.includes(text), text)
})

test('every flagged dip has a matched object and a table row', () => {
  assert.equal(new Set(flagged.map(s => s.object)).size, 96)
  assert.equal(flagged.filter(s => s.raw_removed === 'True').length, 61)
  const table = readFileSync('paper/table.tex', 'utf8')
  for (const s of flagged) {
    assert.ok(s.object && +s.sep_arcsec < 8 && +s.rate_diff_arcsec_h <= 1.1, s.tic)
    assert.match(table, new RegExp(`^${s.tic} &`, 'm'))
  }
})

test('local resources and preprint links resolve in the Pages package', () => {
  const html = readFileSync('index.html', 'utf8')
  for (const [, path] of html.matchAll(/(?:src|href)="(?!https?:)([^"]+)"/g)) assert.ok(readFileSync(path).length, path)
  assert.match(html, /10\.5281\/zenodo\.25523172/)
  assert.match(paper, /10\.5281\/zenodo\.25523172/)
})
