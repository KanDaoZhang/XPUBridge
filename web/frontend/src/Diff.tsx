import { useEffect, useMemo, useState } from 'react'
import { parse } from 'diff2html'
import type { DiffLine } from 'diff2html/lib/types'
import {
  ChevronRight,
  Download,
  FileCode2,
  Folder,
  FolderTree,
  GitCompareArrows,
  ScanLine,
} from 'lucide-react'
import {
  exportUrl,
  go,
  levels,
  request,
  type DiffData,
  type Level,
  type ProjectFile,
  type Result,
} from './api'
import { LevelBadge } from './Overview'

function tree(files: ProjectFile[], active: string, open: (p: string) => void, prefix = '') {
  const dirs = new Map<string, ProjectFile[]>(),
    leaves: ProjectFile[] = []
  for (const f of files) {
    const parts = f.path.slice(prefix.length).split('/')
    if (parts.length === 1) leaves.push(f)
    else {
      const key = parts[0]
      if (!dirs.has(key)) dirs.set(key, [])
      dirs.get(key)!.push(f)
    }
  }
  return (
    <>
      {Array.from(dirs)
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([dir, children]) => (
          <details key={dir} open={active.startsWith(prefix + dir + '/') || undefined}>
            <summary>
              <ChevronRight size={12} />
              <Folder size={14} />
              {dir}
            </summary>
            <div className="tree-indent">{tree(children, active, open, prefix + dir + '/')}</div>
          </details>
        ))}
      {leaves
        .sort((a, b) => a.path.localeCompare(b.path))
        .map((f) => (
          <button
            key={f.path}
            className={'tree-file ' + (active === f.path ? 'selected' : '')}
            onClick={() => open(f.path)}
          >
            <FileCode2 size={14} />
            <span>{f.path.slice(prefix.length)}</span>
            {levels
              .filter((l) => f.counts[l])
              .map((l) => (
                <i title={l} key={l} className={'level-dot ' + l} />
              ))}
          </button>
        ))}
    </>
  )
}
function pairLines(lines: DiffLine[]) {
  const rows: [DiffLine | undefined, DiffLine | undefined][] = []
  let del: DiffLine[] = [],
    ins: DiffLine[] = []
  function flush() {
    for (let i = 0; i < Math.max(del.length, ins.length); i++) rows.push([del[i], ins[i]])
    del = []
    ins = []
  }
  for (const line of lines) {
    if (line.type === 'context') {
      flush()
      rows.push([line, line])
    } else if (line.type === 'delete') del.push(line)
    else ins.push(line)
  }
  flush()
  return rows
}
function Comparison({ data }: { data: DiffData }) {
  const [selected, setSelected] = useState<{ ids: string[]; line?: number }>({ ids: [] })
  const blocks = useMemo(() => (data.patch ? parse(data.patch)[0]?.blocks || [] : []), [data.patch])
  const selectedFindings = data.findings.filter((f) => selected.ids.includes(f.rule_id))
  const rules = [
    ...new Map((selected.ids.length ? selectedFindings : data.findings).map((f) => [f.rule_id, f])).values(),
  ]
  function cell(line: DiffLine | undefined, side: 'old' | 'new') {
    if (!line) return <div className="diff-cell blank" />
    const number = (side === 'old' ? line.oldNumber : line.newNumber)!
    const ids = (side === 'old' ? data.oldRules : data.newRules)[number] || []
    const inner = (
      <>
        <small>{number}</small>
        <code>{line.content}</code>
      </>
    )
    return line.type === 'context' ? (
      <div className="diff-cell">{inner}</div>
    ) : (
      <button
        className={'diff-cell ' + line.type}
        title={ids.join(', ')}
        onClick={() => setSelected({ ids, line: number })}
      >
        {inner}
      </button>
    )
  }
  return (
    <>
      <div className="diff-head">
        <span>
          <FileCode2 size={16} />
          {data.path}
        </span>
        <span className="count">{data.patch ? 'Patched' : 'Unchanged'}</span>
      </div>
      {data.patch ? (
        <>
          <div className="diff-labels">
            <span>Original source</span>
            <span>Migrated source</span>
          </div>
          <div className="code-pane">
            {blocks.map((b, i) => (
              <div key={i}>
                <div className="hunk">{b.header}</div>
                {pairLines(b.lines).map(([a, z], j) => (
                  <div className="code-row" key={j}>
                    {cell(a, 'old')}
                    {cell(z, 'new')}
                  </div>
                ))}
              </div>
            ))}
          </div>
        </>
      ) : (
        <div className="code-pane plain-code">
          <p>Source unchanged</p>
          <pre>{data.source}</pre>
        </div>
      )}
      <div className="rule-info">
        <div className="section-title">
          <ScanLine size={16} />
          <h3>{selected.line ? 'Rules for line ' + selected.line : 'File rules'}</h3>
          {selected.line && (
            <button className="text-button" onClick={() => setSelected({ ids: [] })}>
              Show all
            </button>
          )}
        </div>
        {selected.ids.includes('backend.registration') && (
          <p>
            <code>backend.registration</code> · Register the Ascend PyTorch backend before using its APIs.
          </p>
        )}
        {rules.map((f) => (
          <div className="rule-row" key={f.rule_id}>
            <LevelBadge level={f.level} />
            <div>
              <code>{f.rule_id}</code>
              <p>{f.suggestion}</p>
            </div>
          </div>
        ))}
        {!rules.length && !selected.ids.length && <p>No diagnostic rules matched this file.</p>}
      </div>
    </>
  )
}
export default function Diff({ id, result, file }: { id: string; result: Result; file: string }) {
  const [level, setLevel] = useState<Level | 'All'>('All')
  const filtered = result.files.filter((f) => level === 'All' || f.counts[level] > 0)
  const selected = filtered.find((f) => f.path === file) || filtered.find((f) => f.changed) || filtered[0]
  const path = selected?.path
  const [data, setData] = useState<DiffData | null>(null),
    [error, setError] = useState('')
  useEffect(() => {
    const ac = new AbortController()
    setData(null)
    setError('')
    if (path)
      request<DiffData>('jobs/' + id + '/diff?path=' + encodeURIComponent(path), { signal: ac.signal })
        .then(setData)
        .catch((e) => {
          if (!ac.signal.aborted) setError(e.message)
        })
    return () => ac.abort()
  }, [id, path])
  return (
    <>
      <div className="toolbar">
        <span>
          <GitCompareArrows size={16} />
          {result.files.filter((f) => f.changed).length} changed files
        </span>
        <div>
          <a className="btn" download href={exportUrl(id, 'patch')}>
            <Download />
            Patch
          </a>
          <a className="btn" download href={exportUrl(id, 'zip')}>
            <Download />
            Repository ZIP
          </a>
        </div>
      </div>
      <div className="diff-layout">
        <aside className="panel file-tree">
          <div className="section-title">
            <FolderTree size={16} />
            <h3>Files</h3>
          </div>
          <div className="tabs compact">
            {(['All', ...levels] as const).map((l) => (
              <button className={level === l ? 'active' : ''} key={l} onClick={() => setLevel(l)}>
                {l}
              </button>
            ))}
          </div>
          {tree(filtered, path || '', (p) => go('diff', id, p))}
          {!filtered.length && <p className="empty">No matching files.</p>}
        </aside>
        <section className="panel diff-view">
          {error ? (
            <p role="alert" className="notice">
              {error}
            </p>
          ) : data && data.path === path ? (
            <Comparison key={id + path} data={data} />
          ) : (
            <p className="empty">{path ? 'Loading comparison…' : 'Select a file to inspect.'}</p>
          )}
        </section>
      </div>
    </>
  )
}
