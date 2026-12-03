import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

function makeLine(cells, clues) {
  const transitions = []
  for (const [index, size] of clues.entries()) {
    let state = transitions.length
    transitions.push([state, state + 1])
    for (let filled = 1; filled < size; filled++) {
      state = transitions.length
      transitions.push([-1, state + 1])
    }
    if (index + 1 < clues.length) {
      state = transitions.length
      transitions.push([state + 1, -1])
    }
  }
  const end = transitions.length
  transitions.push([end, -1])
  const width = cells.length
  const n = end + 1
  return {
    cells, end, n,
    zero: Int16Array.from(transitions, row => row[0]),
    one: Int16Array.from(transitions, row => row[1]),
    f: new Float64Array((width + 1) * n),
    b: new Float64Array((width + 1) * n),
    chance: new Float64Array(width)
  }
}

function scan(line, grid, assign, priors) {
  const {cells, n, end, zero, one, f, b, chance} = line
  const length = cells.length
  f.fill(0)
  f[0] = 1
  for (let i = 0; i < length; i++) {
    const cell = grid[cells[i]]
    const at = i * n
    const next = at + n
    const prior = priors?.[i] ?? 0.5
    for (let j = 0; j < n; j++) {
      const count = f[at + j]
      if (!count) continue
      if (cell !== 1 && zero[j] >= 0) f[next + zero[j]] += count * (1 - prior)
      if (cell !== 0 && one[j] >= 0) f[next + one[j]] += count * prior
    }
  }
  const total = f[length * n + end]
  if (!total) return false
  b.fill(0, length * n)
  b[length * n + end] = 1
  for (let i = length - 1; i >= 0; i--) {
    const cell = grid[cells[i]]
    const at = i * n
    const next = at + n
    const prior = priors?.[i] ?? 0.5
    let filled = 0
    let empty = 0
    for (let j = 0; j < n; j++) {
      const off = cell !== 1 && zero[j] >= 0 ? b[next + zero[j]] : 0
      const on = cell !== 0 && one[j] >= 0 ? b[next + one[j]] : 0
      b[at + j] = off * (1 - prior) + on * prior
      filled += f[at + j] * on
      empty += f[at + j] * off
    }
    if (cell !== -1) continue
    if (!filled || !empty) assign(cells[i], filled ? 1 : 0)
    chance[i] = filled / (filled + empty)
  }
  return true
}

function solve(width, height, clues) {
  const area = width * height
  const grid = new Int8Array(area).fill(-1)
  const lines = clues.map((runs, i) => i < height
    ? makeLine(Array.from({length: width}, (_, x) => i * width + x), runs)
    : makeLine(Array.from({length: height}, (_, y) => y * width + i - height), runs))
  const changed = []
  const queued = new Uint8Array(lines.length)
  const queue = []
  let work = 0
  const limit = 430_000_000

  function enqueue(line) {
    if (queued[line]) return
    queued[line] = 1
    queue.push(line)
  }
  function assign(cell, value) {
    grid[cell] = value
    changed.push(cell)
    enqueue(Math.floor(cell / width))
    enqueue(height + cell % width)
  }
  function propagate() {
    for (let i = 0; i < queue.length; i++) {
      const index = queue[i]
      queued[index] = 0
      const line = lines[index]
      work += line.n * line.cells.length
      if (work > limit || !scan(line, grid, assign)) {
        queued.fill(0)
        queue.length = 0
        return false
      }
    }
    queue.length = 0
    return true
  }
  for (let i = 0; i < lines.length; i++) enqueue(i)
  if (!propagate()) return null

  function rollback(checkpoint) {
    while (changed.length > checkpoint) {
      const cell = changed.pop()
      grid[cell] = -1
      enqueue(Math.floor(cell / width))
      enqueue(height + cell % width)
    }
  }

  const messages = lines.map(line => new Float64Array(line.cells.length).fill(0.5))
  const priors = lines.map(line => new Float64Array(line.cells.length))
  function search(depth = 0) {
    if (changed.length === area) return true
    if (work > limit) return false

    for (let round = 0; round < (depth ? 2 : 45); round++) {
      for (let i = 0; i < lines.length; i++) {
        const line = lines[i]
        if (!line.cells.some(cell => grid[cell] === -1)) continue
        const incoming = priors[i]
        for (let j = 0; j < line.cells.length; j++) {
          const cell = line.cells[j]
          const other = i < height
            ? messages[height + cell % width][i]
            : messages[Math.floor(cell / width)][i - height]
          incoming[j] = Math.max(0.0001, Math.min(0.9999, 0.15 + 0.7 * other))
        }
        work += line.n * line.cells.length
        if (work > limit || !scan(line, grid, () => {}, incoming)) return false
        messages[i].set(line.chance)
      }
    }
    let chosen = -1
    let value = 0
    let force = -1
    for (let cell = 0; cell < area; cell++) {
      if (grid[cell] !== -1) continue
      const x = cell % width
      const y = Math.floor(cell / width)
      const a = messages[y][x]
      const b = messages[height + x][y]
      const on = a * b
      const off = (1 - a) * (1 - b)
      const rank = Math.abs(on - off) / (on + off)
      if (rank > force) {
        chosen = cell
        value = Number(on >= off)
        force = rank
      }
    }
    const checkpoint = changed.length
    for (const guess of [value, 1 - value]) {
      assign(chosen, guess)
      if (propagate() && search(depth + 1)) return true
      rollback(checkpoint)
      if (!propagate()) return false
    }
    return false
  }
  return search() ? grid : null
}

const input = process.env.MAKEFUN_INPUT_DIR ?? '/input'
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output'
for (const id of readdirSync(input).sort()) {
  const text = readFileSync(join(input, id, 'puzzle.txt'), 'utf8')
  const lines = text.split(/\r?\n/)
  const [width, height] = lines[0].trim().split(/\s+/).map(Number)
  const clues = lines.slice(1, 1 + width + height).map(line =>
    line.trim().split(/\s+/).map(Number).filter(value => value > 0))
  const grid = solve(width, height, clues)
  const rows = Array.from({length: height}, (_, y) => Array.from({length: width}, (_, x) =>
    grid?.[y * width + x] === 1 ? '#' : '.').join(''))
  const dest = join(output, id)
  mkdirSync(dest, {recursive: true})
  writeFileSync(join(dest, 'solution.txt'), rows.join('\n') + '\n')
}
