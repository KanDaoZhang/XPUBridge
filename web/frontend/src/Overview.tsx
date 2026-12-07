import { useState } from 'react'
import { Cell, Pie, PieChart, Tooltip } from 'recharts'
import {
  Activity,
  ArrowDownUp,
  ArrowRight,
  Box,
  Braces,
  ChevronLeft,
  ChevronRight,
  CircleCheck,
  Clock3,
  Cpu,
  FileCode2,
  Files,
  FolderTree,
  GitBranch,
  GitFork,
  Layers3,
  ListFilter,
  ScanLine,
  Search,
} from 'lucide-react'
import {
  colors,
  format,
  go,
  hardware,
  levels,
  type Demo,
  type Job,
  type Level,
  type ProjectFile,
  type Result,
} from './api'

export function LevelBadge({ level, count }: { level: Level; count?: number }) {
  return (
    <span className={'level-badge ' + level}>
      {level}
      {count !== undefined && <b>{count}</b>}
    </span>
  )
}
function Chip({ isAmd }: { isAmd: boolean }) {
  return (
    <div className="chip-art" aria-hidden="true">
      <div className="pcb-grid" />
      <div className="pcb-board">
        <i className="track t1" />
        <i className="track t2" />
        <i className="track t3" />
        <i className="track t4" />
        <div className="die layer0" />
        <div className="die layer1" />
        <div className="die layer2" />
        <div className="die layer3">
          <Cpu size={29} strokeWidth={1.3} />
          <b>{isAmd ? 'GPU' : 'NPU'}</b>
        </div>
      </div>
    </div>
  )
}
function ProjectBanner({ job, demo }: { job: Job; demo?: Demo }) {
  return (
    <section className="project-banner">
      <Chip isAmd={job.target === 'mi300x'} />
      <div className="project-content">
        <div className="project-eyebrow">
          <span className="project-icon">
            <Box size={15} />
          </span>{' '}
          ACTIVE PROJECT <span className="demo-tag">{demo ? 'Demo snapshot' : 'Local scan'}</span>
        </div>
        <h2>{job.name}</h2>
        <div className="project-meta">
          <span>
            <GitFork size={14} />
            {demo?.source || job.source}
          </span>
          {demo && (
            <span title={'Pinned commit ' + demo.revision}>
              <GitBranch size={13} />
              {demo.revision.slice(0, 7)}
            </span>
          )}
          <span>
            <Cpu size={14} />
            {hardware[job.target]}
          </span>
        </div>
      </div>
    </section>
  )
}
const descriptions = { L1: 'API mappings', L2: 'Review required', L3: 'Native blockers' }
function DirectoryMap({ files, open }: { files: ProjectFile[]; open: (path: string) => void }) {
  const groups = new Map<string, { score: number; count: number; highest: ProjectFile }>()
  for (const file of files) {
    const path = file.path.split('/').slice(0, -1).join('/') || '/'
    const group = groups.get(path) ?? { score: 0, count: 0, highest: file }
    group.score += file.score
    group.count++
    if (file.score > group.highest.score) group.highest = file
    groups.set(path, group)
  }
  const ordered = [...groups].sort((a, b) => b[1].score - a[1].score || a[0].localeCompare(b[0]))
  const max = Math.max(1, ordered[0]?.[1].score ?? 0)
  return (
    <div className="grid grid-cols-2 content-start gap-2 overflow-auto px-4 pb-3 max-h-48 grow">
      {ordered.map(([path, group]) => (
        <button
          key={path}
          onClick={() => open(group.highest.path)}
          title={path + ' · inspect ' + group.highest.path}
          className="text-left border border-white/10 rounded-md px-2.5 py-2"
          style={{ backgroundColor: 'rgba(144, 106, 190,' + (0.08 + (0.55 * group.score) / max) + ')' }}
        >
          <code className="block truncate text-xs">{path}</code>
          <small className="text-[10px] text-zinc-300">
            {group.score} points · {group.count} files
          </small>
        </button>
      ))}
      {!ordered.length && <p className="empty">No scanned directories.</p>}
    </div>
  )
}
export function Inventory({ files, open }: { files: ProjectFile[]; open: (path: string) => void }) {
  const [q, setQ] = useState(''),
    [page, setPage] = useState(0)
  const filtered = files.filter((f) => f.path.toLowerCase().includes(q.toLowerCase()))
  const last = Math.max(0, Math.ceil(filtered.length / 5) - 1),
    current = Math.min(last, page)
  return (
    <section className="panel inventory">
      <div className="panel-head">
        <div className="section-title">
          <Files size={17} />
          <h3>File inventory</h3>
          <span className="count">{files.length}</span>
        </div>
        <label className="search">
          <Search size={14} />
          <input
            aria-label="Find a file"
            value={q}
            onChange={(e) => {
              setQ(e.target.value)
              setPage(0)
            }}
            placeholder="Find a file…"
          />
        </label>
      </div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>FILE PATH</th>
              <th>FINDINGS</th>
              <th>PATCH STATUS</th>
              <th aria-label="Open" />
            </tr>
          </thead>
          <tbody>
            {filtered.slice(current * 5, current * 5 + 5).map((f) => (
              <tr key={f.path}>
                <td>
                  <button className="file-link" onClick={() => open(f.path)}>
                    <FileCode2 size={15} />
                    {f.path}
                  </button>
                </td>
                <td>
                  <div className="badges">
                    {levels
                      .filter((l) => f.counts[l])
                      .map((l) => (
                        <LevelBadge key={l} level={l} count={f.counts[l]} />
                      ))}
                    {!levels.some((l) => f.counts[l]) && '—'}
                  </div>
                </td>
                <td>
                  {f.changed ? (
                    <span className="status-green">
                      <CircleCheck size={13} /> Patch ready
                    </span>
                  ) : (
                    'Unchanged'
                  )}
                </td>
                <td>
                  <button aria-label={'View ' + f.path} onClick={() => open(f.path)}>
                    <ChevronRight size={14} />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!filtered.length && <p className="empty">No matching files.</p>}
      {last > 0 && (
        <div className="pagination">
          <span>
            {current * 5 + 1}–{Math.min(filtered.length, current * 5 + 5)} of {filtered.length} files
          </span>
          <button aria-label="Previous files" disabled={!current} onClick={() => setPage(current - 1)}>
            <ChevronLeft size={16} />
          </button>
          <button aria-label="Next files" disabled={current === last} onClick={() => setPage(current + 1)}>
            <ChevronRight size={16} />
          </button>
        </div>
      )}
    </section>
  )
}
export default function Overview({ job, result: r, demo }: { job: Job; result: Result; demo?: Demo }) {
  const [map, setMap] = useState(false)
  const s = r.summary,
    open = (path: string) => go('diff', job.id, path)
  const risks = r.files.filter((f) => f.score > 0).slice(0, 5),
    maxScore = Math.max(1, ...risks.map((f) => f.score))
  const pie = levels.map((l) => ({ name: l, value: s.counts[l], color: colors[l] }))
  return (
    <>
      <ProjectBanner job={job} demo={demo} />
      <div className="kpi-grid">
        <div className="kpi">
          <div className="kpi-label">
            <span className="metric-icon mint">
              <Activity />
            </span>
            Migration readiness
          </div>
          <div className="metric mint-text">
            {r.readiness ?? '—'}
            <small>/ 100</small>
          </div>
          <div className="progress-track">
            <i style={{ width: (r.readiness ?? 0) + '%' }} />
          </div>
        </div>
        <div className="kpi">
          <div className="kpi-label">
            <span className="metric-icon blue">
              <ScanLine />
            </span>
            Files scanned
          </div>
          <div className="metric">{format(s.files_scanned)}</div>
          <p>
            <Braces />
            {format(s.lines_scanned)} lines of code
          </p>
        </div>
        <div className="kpi">
          <div className="kpi-label">
            <span className="metric-icon amber">
              <Layers3 />
            </span>
            Migration findings
          </div>
          <div className="metric">{format(s.total_findings)}</div>
          <div className="mini-legend">
            {levels.map((l) => (
              <span key={l}>
                <i style={{ background: colors[l] }} />
                {l} <b>{s.counts[l]}</b>
              </span>
            ))}
          </div>
        </div>
        <div
          className="kpi"
          title="Estimate: 15 minutes per automatically rewritten finding, 8 hours per engineer-day."
        >
          <div className="kpi-label">
            <span className="metric-icon violet">
              <Clock3 />
            </span>
            Est. effort saved
          </div>
          <div className="metric">
            {r.daysSaved}
            <small>days</small>
          </div>
          <p>
            <CircleCheck />
            {r.automatic} automated fixes
          </p>
        </div>
      </div>
      {!!r.errors.length && (
        <details className="notice">
          <summary>Incomplete scan · {r.errors.length} source errors</summary>
          {r.errors.map((e) => (
            <p key={e.path}>
              {e.path} · {e.message}
            </p>
          ))}
        </details>
      )}
      <div className="visual-grid">
        <section className="panel ranked">
          <div className="panel-head">
            <div className="section-title">
              <ArrowDownUp size={17} />
              <h3>{map ? 'Directory risk map' : 'File risk ranking'}</h3>
            </div>
            <button className="text-button" aria-pressed={map} onClick={() => setMap(!map)}>
              <FolderTree size={13} />
              {map ? 'File ranking' : 'Directory map'}
            </button>
          </div>
          {map ? (
            <DirectoryMap files={r.files} open={open} />
          ) : (
            <div className="bars">
              {risks.map((f, i) => (
                <button key={f.path} onClick={() => open(f.path)} title={f.path}>
                  <span className="rank-number">{String(i + 1).padStart(2, '0')}</span>
                  <span className="bar-name">{f.path}</span>
                  <span className="bar-track">
                    <i style={{ width: (100 * f.score) / maxScore + '%', opacity: 1 - i * 0.12 }} />
                  </span>
                  <b>{f.score}</b>
                </button>
              ))}
              {!risks.length && <p className="empty">No scored files in this scan.</p>}
            </div>
          )}
          <div className="panel-foot">
            <span>
              {map ? 'Select a directory to inspect its highest-risk file' : 'Ranked by SDK complexity score'}
            </span>
            <button onClick={() => go('diff', job.id)}>
              Inspect files <ArrowRight size={13} />
            </button>
          </div>
        </section>
        <section className="panel distribution">
          <div className="panel-head">
            <div className="section-title">
              <ListFilter size={17} />
              <h3>Finding distribution</h3>
            </div>
          </div>
          <div className="donut-layout">
            <div className="donut">
              <PieChart width={150} height={150}>
                <Pie
                  data={s.total_findings ? pie : [{ name: 'No findings', value: 1, color: '#34353c' }]}
                  dataKey="value"
                  innerRadius={53}
                  outerRadius={69}
                  startAngle={90}
                  endAngle={-270}
                  paddingAngle={s.total_findings ? 3 : 0}
                  stroke="none"
                  cornerRadius={3}
                  isAnimationActive={false}
                >
                  {(s.total_findings ? pie : [{ name: 'empty', color: '#34353c' }]).map((d) => (
                    <Cell key={d.name} fill={d.color} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{ background: '#23242a', border: '1px solid #46434f', borderRadius: 6 }}
                  itemStyle={{ color: 'white' }}
                />
              </PieChart>
              <div className="donut-center">
                <strong>{s.total_findings}</strong>
                <small>FINDINGS</small>
              </div>
            </div>
            <div className="chart-legend">
              {levels.map((l) => (
                <div key={l}>
                  <i style={{ background: colors[l] }} />
                  <span>
                    <b>{l}</b>
                    <small>{descriptions[l]}</small>
                  </span>
                  <strong>{s.counts[l]}</strong>
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>
      <Inventory files={r.files} open={open} />
    </>
  )
}
