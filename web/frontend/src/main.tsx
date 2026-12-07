import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Aperture,
  ArrowDownToLine,
  Blocks,
  ChartColumn,
  Box,
  ChevronDown,
  ChevronRight,
  FileText,
  FlaskConical,
  Gauge,
  GitCompareArrows,
  History,
  LayoutDashboard,
  Menu,
  Network,
  Orbit,
  Plus,
  Terminal,
  X,
} from 'lucide-react'
import '@fontsource-variable/dm-sans'
import '@fontsource/ibm-plex-mono/400.css'
import { exportUrl, go, locationState, request, type Demo, type Job, type Page, type Result } from './api'
import Benchmarks from './Benchmarks'
import Overview from './Overview'
import { JobList, NewJob, Progress } from './Jobs'
import Performance from './Performance'
import './styles.css'
const Diff = lazy(() => import('./Diff'))
const demoIcons = [Box, Aperture, Orbit]
const pages: Record<Page, { title: string; label: string; subtitle: string }> = {
  overview: {
    title: 'Migration overview',
    label: 'Overview',
    subtitle: 'Project diagnostics and hardware migration readiness.',
  },
  diff: {
    title: 'Code diff',
    label: 'Code diff',
    subtitle: 'Inspect AST rewrites and their migration rules.',
  },
  performance: {
    title: 'Performance & ROI',
    label: 'Performance',
    subtitle: 'Explore operator hotspots and model monthly compute savings.',
  },
  benchmarks: {
    title: '30-Repo Benchmark',
    label: '30-Repo Benchmark',
    subtitle: 'Migration results and CPU Mock checks from pinned upstream commits.',
  },
  jobs: {
    title: 'Migration jobs',
    label: 'Job history',
    subtitle: 'Track submitted scans and reopen their assessments.',
  },
  new: {
    title: 'New migration job',
    label: 'New scan',
    subtitle: 'Connect a project and choose its target hardware.',
  },
}
function App() {
  const [route, setRoute] = useState(locationState),
    [demos, setDemos] = useState<Demo[]>([]),
    [version, setVersion] = useState('')
  const [job, setJob] = useState<Job>(),
    [result, setResult] = useState<Result>(),
    [error, setError] = useState(''),
    [retry, setRetry] = useState(0)
  const [drawer, setDrawer] = useState(false),
    [exports, setExports] = useState(false),
    exportMenu = useRef<HTMLDivElement>(null)
  const { page, id, file } = route,
    meta = pages[page],
    demo = demos.find((d) => d.id === id)
  useEffect(() => {
    const change = () => {
      setRoute(locationState())
      setDrawer(false)
      setExports(false)
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  useEffect(() => {
    request<Demo[]>('demos')
      .then(setDemos)
      .catch(() => setDemos([]))
    const health = () =>
      request<{ version: string }>('health')
        .then((h) => setVersion(h.version))
        .catch(() => setVersion('offline'))
    void health()
    const t = setInterval(health, 30000)
    return () => clearInterval(t)
  }, [retry])
  useEffect(() => {
    if (!exports && !drawer) return
    const click = (e: PointerEvent) => {
      if (!exportMenu.current?.contains(e.target as Node)) setExports(false)
    }
    const esc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setExports(false)
        setDrawer(false)
      }
    }
    document.addEventListener('pointerdown', click)
    document.addEventListener('keydown', esc)
    return () => {
      document.removeEventListener('pointerdown', click)
      document.removeEventListener('keydown', esc)
    }
  }, [exports, drawer])
  const needsJob = page === 'overview' || page === 'diff' || page === 'performance'
  useEffect(() => {
    if (!needsJob) return
    const ac = new AbortController()
    let socket: WebSocket | undefined,
      timer: number | undefined,
      terminal = false
    setJob(undefined)
    setResult(undefined)
    setError('')
    const fail = (e: Error) => {
      if (!ac.signal.aborted) setError(e.message)
    }
    async function accept(j: Job) {
      if (ac.signal.aborted || terminal) return
      setJob(j)
      setError('')
      if (j.status === 'completed' || j.status === 'failed') {
        terminal = true
        clearTimeout(timer)
        if (j.status === 'completed')
          try {
            const r = await request<Result>('jobs/' + id + '/result', { signal: ac.signal })
            if (!ac.signal.aborted) setResult(r)
          } catch (e) {
            fail(e as Error)
          }
      }
    }
    async function poll() {
      if (ac.signal.aborted || terminal) return
      try {
        await accept(await request<Job>('jobs/' + id, { signal: ac.signal }))
      } catch (e) {
        fail(e as Error)
      }
      if (!terminal && !ac.signal.aborted) timer = window.setTimeout(poll, 900)
    }
    async function start() {
      try {
        const j = await request<Job>('jobs/' + id, { signal: ac.signal })
        await accept(j)
        if (!ac.signal.aborted && !terminal) {
          socket = new WebSocket(
            (location.protocol === 'https:' ? 'wss://' : 'ws://') +
              location.host +
              '/api/jobs/' +
              id +
              '/events',
          )
          socket.onmessage = (e) => {
            void accept(JSON.parse(e.data) as Job)
          }
          socket.onclose = () => {
            if (!ac.signal.aborted && !terminal) void poll()
          }
        }
      } catch (e) {
        fail(e as Error)
      }
    }
    void start()
    return () => {
      ac.abort()
      clearTimeout(timer)
      if (socket) {
        socket.onclose = null
        socket.close()
      }
    }
  }, [id, retry, needsJob])
  const nav = (next: Page) => go(next, id)
  const menuItems = [
    ['overview', LayoutDashboard],
    ['diff', GitCompareArrows],
    ['performance', Gauge],
    ['benchmarks', ChartColumn],
    ['jobs', History],
  ] as const
  const visibleJob = job?.id === id ? job : undefined
  return (
    <div className="app">
      {drawer && (
        <button className="backdrop" aria-label="Close navigation" onClick={() => setDrawer(false)} />
      )}
      <aside className={'sidebar ' + (drawer ? 'open' : '')}>
        <div className="brand">
          <img src="/mark.svg" alt="" />
          <span>
            NPU <b>Port</b>
          </span>
          <button className="mobile-close" onClick={() => setDrawer(false)} aria-label="Close navigation">
            <X size={18} />
          </button>
        </div>
        <div className="workspace-box">
          <span className="workspace-icon">
            <Blocks size={17} />
          </span>
          <span>
            <strong>Local workspace</strong>
            <small>Private deployment</small>
          </span>
        </div>
        <div className="nav-group">
          <div className="nav-caption">WORKSPACE</div>
          {menuItems.map(([p, Icon]) => (
            <button key={p} className={'nav-link ' + (page === p ? 'active' : '')} onClick={() => nav(p)}>
              <Icon size={17} />
              {pages[p].label}
              {p === 'performance' && <span className="pro">PRO</span>}
            </button>
          ))}
        </div>
        <div className="nav-group demo-nav">
          <div className="nav-caption">
            DEMO PROJECTS <FlaskConical size={12} />
          </div>
          {demos.map((d, i) => {
            const Icon = demoIcons[i % 3]
            return (
              <button
                className={'nav-link ' + (d.id === id ? 'current-demo' : '')}
                key={d.id}
                onClick={() => go('overview', d.id)}
              >
                <span className={'demo-symbol demo-' + i}>
                  <Icon size={15} />
                </span>
                {d.name}
                {d.id === id && <i className="current-dot" />}
              </button>
            )
          })}
        </div>
        <div className="sidebar-bottom">
          <Terminal size={17} />
          <span>npu-port SDK</span>
          <code>{version && version !== 'offline' ? 'v' + version : '—'}</code>
        </div>
      </aside>
      <div className="app-main">
        <header className="topbar">
          <div>
            <button className="mobile-menu" onClick={() => setDrawer(true)} aria-label="Open navigation">
              <Menu size={19} />
            </button>
            <Network size={15} />
            <span>Workspace</span>
            <ChevronRight size={13} />
            <b>{meta.label}</b>
          </div>
          <div className="engine">
            <i className={version && version !== 'offline' ? 'online' : ''} />
            {version === 'offline' ? 'Engine offline' : version ? 'Engine online' : 'Connecting'}
          </div>
        </header>
        <main>
          <div className="page-head">
            <div>
              <h1>{meta.title}</h1>
              <p>{meta.subtitle}</p>
            </div>
            <div className="head-buttons">
              {needsJob && visibleJob?.status === 'completed' && (
                <div className="export-wrap" ref={exportMenu}>
                  <button className="btn" aria-expanded={exports} onClick={() => setExports(!exports)}>
                    <ArrowDownToLine />
                    Export report
                    <ChevronDown size={13} />
                  </button>
                  {exports && (
                    <div className="export-menu">
                      {['html', 'pdf'].map((fmt) => (
                        <a key={fmt} download href={exportUrl(id, fmt)} onClick={() => setExports(false)}>
                          <FileText size={15} />
                          {fmt.toUpperCase()} assessment
                        </a>
                      ))}
                    </div>
                  )}
                </div>
              )}
              {page !== 'new' && (
                <button className="btn primary" onClick={() => nav('new')}>
                  <Plus />
                  New scan
                </button>
              )}
            </div>
          </div>
          {page === 'new' ? (
            <NewJob demos={demos} id={id} />
          ) : page === 'jobs' ? (
            <JobList id={id} />
          ) : page === 'benchmarks' ? (
            <Benchmarks />
          ) : error ? (
            <div role="alert" className="notice">
              {error}{' '}
              <button className="text-button" onClick={() => setRetry(retry + 1)}>
                Retry
              </button>
            </div>
          ) : visibleJob && visibleJob.status !== 'completed' ? (
            <Progress job={visibleJob} />
          ) : visibleJob && result ? (
            page === 'overview' ? (
              <Overview key={id} job={visibleJob} result={result} demo={demo} />
            ) : page === 'diff' ? (
              <Suspense fallback={<p className="empty">Loading comparison…</p>}>
                <Diff key={id} result={result} file={file} id={id} />
              </Suspense>
            ) : (
              <Performance key={id} id={id} result={result} />
            )
          ) : (
            <div className="panel empty">Loading assessment…</div>
          )}
        </main>
      </div>
    </div>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
