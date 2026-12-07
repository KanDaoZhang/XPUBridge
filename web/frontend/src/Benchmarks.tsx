import { useEffect, useState } from 'react'
import { Braces, CircleCheck, GitFork, ScanLine } from 'lucide-react'
import { format, request, type Counts } from './api'

type Backend = 'ascend' | 'rocm'
interface Measurement {
  before: Counts
  after: Counts
  lines: number
  python_files: number
  ast_parsed: number
  scan_errors: { before: unknown[]; after: unknown[] }
  l1_clearance: number | null
  runtime: { status: string }
}
interface BenchmarkRun {
  started_utc: string
  expected: number
  environment: { 'npu-port': string }
  targets: {
    name: string
    url: string
    commit: string
    category: string
    backends: Partial<Record<Backend, Measurement>>
  }[]
}
const percent = (value: number | null) =>
  value === null ? '—' : value.toLocaleString('en-US', { style: 'percent', maximumFractionDigits: 2 })

export default function Benchmarks() {
  const [run, setRun] = useState<BenchmarkRun>()
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [track, setTrack] = useState('')
  const [backend, setBackend] = useState<Backend>('ascend')
  useEffect(() => {
    const ac = new AbortController()
    setError('')
    request<BenchmarkRun>('benchmarks', { signal: ac.signal })
      .then(setRun)
      .catch((e: Error) => {
        if (!ac.signal.aborted) setError(e.message)
      })
    return () => ac.abort()
  }, [attempt])
  if (error)
    return (
      <div role="alert" className="notice">
        {error}{' '}
        <button className="text-button" onClick={() => setAttempt(attempt + 1)}>
          Retry
        </button>
      </div>
    )
  if (!run) return <div className="panel empty">Loading benchmark results…</div>

  const tracks = [...new Set(run.targets.map((r) => r.category))]
  const rows = run.targets.filter((r) => !track || r.category === track)
  const expected = track ? rows.length : run.expected
  const scans = rows.flatMap((r) => {
    const m = r.backends[backend]
    return m?.before && !m.scan_errors.before.length && !m.scan_errors.after.length ? [m] : []
  })
  const rates = scans.flatMap((m) => (m.l1_clearance === null ? [] : [m.l1_clearance]))
  const parsed = scans.reduce((sum, m) => sum + m.ast_parsed, 0)
  const files = scans.reduce((sum, m) => sum + m.python_files, 0)
  const passed = rows.filter((r) => r.backends[backend]?.runtime?.status === 'pass').length
  const cards = [
    {
      label: 'Repository coverage',
      value: scans.length + '/' + expected,
      detail: format(scans.reduce((n, m) => n + m.lines, 0)) + ' source lines',
      Icon: GitFork,
      color: 'violet',
    },
    {
      label: 'AST parse rate',
      value: percent(files ? parsed / files : null),
      detail: parsed + '/' + files + ' Python files',
      Icon: Braces,
      color: 'blue',
    },
    {
      label: 'L1 clearance',
      value: percent(rates.length ? rates.reduce((a, b) => a + b, 0) / rates.length : null),
      detail: 'Mean across ' + rates.length + ' repos with initial L1 findings',
      Icon: ScanLine,
      color: 'amber',
    },
    {
      label: 'CPU Mock passed',
      value: passed + '/' + expected,
      detail: 'Pinned component probes',
      Icon: CircleCheck,
      color: 'mint',
    },
  ]
  return (
    <>
      <div className="benchmark-filters">
        <label>
          Track{' '}
          <select value={track} onChange={(e) => setTrack(e.target.value)}>
            <option value="">All tracks</option>
            {tracks.map((t) => (
              <option key={t}>{t}</option>
            ))}
          </select>
        </label>
        <label>
          Backend{' '}
          <select value={backend} onChange={(e) => setBackend(e.target.value as Backend)}>
            <option value="ascend">Ascend</option>
            <option value="rocm">ROCm</option>
          </select>
        </label>
      </div>
      <div className="kpi-grid">
        {cards.map(({ label, value, detail, Icon, color }) => (
          <section className="kpi" key={label}>
            <div className="kpi-label">
              <span className={'metric-icon ' + color}>
                <Icon />
              </span>
              {label}
            </div>
            <div className="metric">{value}</div>
            <p>{detail}</p>
          </section>
        ))}
      </div>
      <section className="panel">
        <div className="panel-head">
          <h2>Repository results</h2>
          <a href="/api/benchmarks" download="results.json" className="text-button">
            Download JSON
          </a>
        </div>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                {['Repository', 'Commit', 'Track', 'Lines', 'L1 before → after', 'AST files', 'CPU Mock'].map(
                  (h) => (
                    <th key={h} scope="col">
                      {h}
                    </th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const m = r.backends[backend]
                return (
                  <tr key={r.name}>
                    <td>{r.name}</td>
                    <td>
                      <a className="file-link" href={r.url.replace(/\.git$/, '') + '/commit/' + r.commit}>
                        {r.commit.slice(0, 10)}
                      </a>
                    </td>
                    <td>{r.category}</td>
                    <td>{m?.before ? format(m.lines) : '—'}</td>
                    <td>{m?.before ? m.before.L1 + ' → ' + m.after.L1 : '—'}</td>
                    <td>{m?.before ? m.ast_parsed + '/' + m.python_files : '—'}</td>
                    <td className={m?.runtime?.status === 'pass' ? 'mint-text' : ''}>
                      {m?.runtime?.status ?? '—'}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <div className="panel-foot">
          Recorded {run.started_utc.slice(0, 10)} UTC · npu-port {run.environment['npu-port']}
        </div>
      </section>
    </>
  )
}
