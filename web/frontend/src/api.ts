export type Page = 'overview' | 'diff' | 'performance' | 'jobs' | 'new' | 'benchmarks'
export type Level = 'L1' | 'L2' | 'L3'
export const levels: Level[] = ['L1', 'L2', 'L3']
export const colors = { L1: '#a28af5', L2: '#50cbbd', L3: '#f4b271' }
export const hardware = { '910b': 'Ascend 910B', '910c': 'Ascend 910C', mi300x: 'AMD MI300X' }
export type Target = keyof typeof hardware
export interface Job {
  id: string
  name: string
  source: string
  target: Target
  status: 'queued' | 'running' | 'failed' | 'completed'
  progress: number
  logs: string[]
  created: string | null
}
export interface Demo extends Pick<Job, 'id' | 'name' | 'source' | 'target'> {
  revision: string
  description: string
  scope: string
}
export type Counts = Record<Level, number>
export interface ProjectFile {
  path: string
  score: number
  changed: boolean
  counts: Counts
}
export interface Finding {
  rule_id: string
  suggestion: string
  line: number
  column: number
  level: Level
  snippet: string
}
export interface Risk {
  rule_id: string
  optimization: string
  path: string
  line: number
  savings_pct: [number, number]
}
export interface Result {
  summary: {
    files_scanned: number
    lines_scanned: number
    total_findings: number
    counts: Counts
    error_count: number
  }
  readiness: number | null
  daysSaved: number
  automatic: number
  files: ProjectFile[]
  risks: Risk[]
  errors: { path: string; message: string }[]
}
export interface DiffData {
  path: string
  patch: string
  source: string
  findings: Finding[]
  oldRules: Record<number, string[]>
  newRules: Record<number, string[]>
}
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch('/api/' + path, init)
  if (!response.ok) {
    const error = await response.json().catch(() => null)
    throw new Error(
      typeof error?.detail === 'string' ? error.detail : 'Request failed (' + response.status + ')',
    )
  }
  return response.json()
}
export function locationState() {
  const [page, id, ...rest] = location.hash.slice(1).split('/')
  return {
    page: (['diff', 'performance', 'jobs', 'new', 'benchmarks'].includes(page) ? page : 'overview') as Page,
    id: id || 'demo-nanogpt',
    file: new URLSearchParams(rest.join('/')).get('file') || '',
  }
}
export function go(page: Page, id: string, file = '') {
  location.hash = page + '/' + id + (file ? '/file=' + encodeURIComponent(file) : '')
}
export const format = (value: number) => value.toLocaleString('en-US')
export const exportUrl = (id: string, fmt: string) => '/api/jobs/' + id + '/export/' + fmt
