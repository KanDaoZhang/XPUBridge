import { useEffect, useState, type FormEvent } from 'react'
import {
  ArrowRight,
  Braces,
  Check,
  ChevronRight,
  Cpu,
  FileArchive,
  FolderOpen,
  GitFork,
  History,
  LoaderCircle,
  Play,
  ScanLine,
  Terminal,
  Upload,
} from 'lucide-react'
import { go, hardware, request, type Demo, type Job, type Target } from './api'

export function NewJob({ demos, id }: { demos: Demo[]; id: string }) {
  const [kind, setKind] = useState<'git' | 'local' | 'zip'>('git'),
    [target, setTarget] = useState<Target>('910b')
  const [source, setSource] = useState(''),
    [archive, setArchive] = useState<File>(),
    [rules, setRules] = useState<File>()
  const [error, setError] = useState(''),
    [busy, setBusy] = useState(false)
  async function submit(e: FormEvent) {
    e.preventDefault()
    setError('')
    setBusy(true)
    const form = new FormData()
    form.set('kind', kind)
    form.set('target', target)
    form.set('source', source)
    if (kind === 'zip' && archive) form.set('archive', archive)
    if (rules) form.set('custom_rules', rules)
    try {
      const job = await request<Job>('jobs', { method: 'POST', body: form })
      go('overview', job.id)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <>
      <form onSubmit={submit} className="panel job-form">
        <div className="section-title">
          <GitFork size={18} />
          <h3>Project source</h3>
        </div>
        <div className="tabs">
          {(
            [
              ['git', 'Git repository', GitFork],
              ['local', 'Local path', FolderOpen],
              ['zip', 'ZIP archive', FileArchive],
            ] as const
          ).map(([k, label, Icon]) => (
            <button
              type="button"
              className={k === kind ? 'active' : ''}
              key={k}
              onClick={() => {
                setKind(k)
                setSource('')
                setError('')
              }}
            >
              <Icon size={14} />
              {label}
            </button>
          ))}
        </div>
        {kind === 'zip' ? (
          <label className="upload">
            <Upload size={20} />
            {archive?.name || 'Choose a .zip source archive'}
            <input type="file" accept=".zip" required onChange={(e) => setArchive(e.target.files?.[0])} />
          </label>
        ) : (
          <label className="field">
            {kind === 'git' ? 'Public repository URL' : 'Project directory'}
            <input
              type={kind === 'git' ? 'url' : 'text'}
              value={source}
              required
              onChange={(e) => setSource(e.target.value)}
              placeholder={kind === 'git' ? 'https://github.com/owner/project' : 'tests/fixtures/one_step'}
            />
          </label>
        )}
        <div className="field">
          Target hardware
          <div className="hardware-options">
            {(Object.entries(hardware) as [Target, string][]).map(([key, label]) => (
              <button
                type="button"
                aria-pressed={target === key}
                key={key}
                className={key === target ? 'selected' : ''}
                onClick={() => setTarget(key)}
              >
                <Cpu size={19} />
                <span>
                  {label}
                  <small>{key === 'mi300x' ? 'ROCm' : 'torch_npu'}</small>
                </span>
                {key === target && <Check size={15} />}
              </button>
            ))}
          </div>
        </div>
        <label className="field">
          Custom YAML rules <span className="pro">ENTERPRISE</span>
          <input
            type="file"
            aria-label="Custom YAML rules"
            accept=".yaml,.yml"
            onChange={(e) => setRules(e.target.files?.[0])}
          />
        </label>
        {error && (
          <p className="notice" role="alert">
            {error}
          </p>
        )}
        <div className="form-actions">
          <button type="button" className="btn" onClick={() => go('overview', id)}>
            Cancel
          </button>
          <button className="btn primary" disabled={busy}>
            {busy ? <LoaderCircle className="spin" /> : <ScanLine />}
            {busy ? 'Submitting…' : 'Start scan'}
          </button>
        </div>
      </form>
      <div className="section-title standalone">
        <Play size={16} />
        <h3>Offline demos</h3>
      </div>
      <div className="demo-cards">
        {demos.map((d) => (
          <button className="panel" key={d.id} onClick={() => go('overview', d.id)}>
            <div>
              <Braces size={16} />
              <ArrowRight size={16} />
            </div>
            <h3>{d.name}</h3>
            <p>{d.description}</p>
            <small>
              {hardware[d.target]} · {d.scope}
            </small>
          </button>
        ))}
      </div>
    </>
  )
}
export function JobList({ id }: { id: string }) {
  const [jobs, setJobs] = useState<Job[]>(),
    [error, setError] = useState('')
  useEffect(() => {
    const ac = new AbortController()
    const read = () =>
      request<Job[]>('jobs', { signal: ac.signal })
        .then((j) => {
          setJobs(j)
          setError('')
        })
        .catch((e) => {
          if (!ac.signal.aborted) setError(e.message)
        })
    void read()
    const t = setInterval(read, 3000)
    return () => {
      ac.abort()
      clearInterval(t)
    }
  }, [])
  return (
    <section className="panel">
      <div className="panel-head">
        <div className="section-title">
          <History size={16} />
          <h3>Scan history</h3>
        </div>
      </div>
      {error && <p className="notice">{error}</p>}
      {jobs?.map((j) => (
        <button className="job-row" key={j.id} onClick={() => go('overview', j.id)}>
          <span className="metric-icon violet">
            <GitFork />
          </span>
          <span>
            <b>{j.name}</b>
            <small>
              {hardware[j.target]} · {j.created && new Date(j.created).toLocaleString()}
            </small>
          </span>
          <span className={'job-status ' + j.status}>{j.status}</span>
          <ChevronRight size={15} />
        </button>
      ))}
      {jobs?.length === 0 && (
        <div className="empty">
          <p>Your local scans will appear here.</p>
          <button className="btn" onClick={() => go('new', id)}>
            Create a scan <ArrowRight />
          </button>
        </div>
      )}
      {!jobs && !error && <p className="empty">Loading history…</p>}
    </section>
  )
}
export function Progress({ job }: { job: Job }) {
  return (
    <section className="panel progress-panel" aria-live="polite">
      <div className="section-title">
        <Terminal size={18} />
        <h3>{job.name}</h3>
        <span className="count">
          {job.status} · {job.progress}%
        </span>
      </div>
      <div className="progress-track">
        <i style={{ width: job.progress + '%' }} />
      </div>
      <ol>
        {job.logs.map((msg, i) => (
          <li key={i}>
            <span>{String(i + 1).padStart(2, '0')}</span>
            {msg}
          </li>
        ))}
      </ol>
      {job.status === 'failed' && (
        <button className="btn" onClick={() => go('new', job.id)}>
          Create another scan
        </button>
      )}
    </section>
  )
}
