import { useState } from 'react'
import { ArrowUpRight, Cpu, Gauge, SlidersHorizontal, Sparkles } from 'lucide-react'
import { format, go, type Result } from './api'
const riskNames: Record<string, string> = {
  rmsnorm: 'Unfused RMSNorm',
  rope: 'Rotary position embedding',
  swiglu: 'Unfused SwiGLU',
  attention: 'Unfused attention',
  host_sync: 'Implicit host synchronization',
  dynamic_shape: 'Dynamic shape recompilation',
}
export default function Performance({ id, result }: { id: string; result: Result }) {
  const [cards, setCards] = useState(16),
    [price, setPrice] = useState(1800),
    [hours, setHours] = useState(360),
    [share, setShare] = useState(25)
  const risks = result.risks,
    base = (cards * price * hours) / 720,
    fraction = share / 100
  const mean = (i: 0 | 1) =>
    risks.length ? risks.reduce((sum, r) => sum + r.savings_pct[i], 0) / risks.length / 100 : 0
  const low = base * fraction * mean(0),
    high = base * fraction * mean(1)
  function slider(
    label: string,
    value: number,
    max: number,
    min: number,
    step: number,
    unit: string,
    set: (x: number) => void,
  ) {
    return (
      <label className="slider">
        <span>
          {label}
          <b>
            {format(value)} {unit}
          </b>
        </span>
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => set(+e.target.value)}
        />
      </label>
    )
  }
  return (
    <>
      <div className="roi-grid">
        <section className="panel controls">
          <div className="section-title">
            <SlidersHorizontal size={17} />
            <h3>Cluster assumptions</h3>
          </div>
          {slider('Cluster size', cards, 512, 1, 1, 'cards', setCards)}
          {slider('Monthly cost per card', price, 10000, 0, 50, 'USD', setPrice)}
          {slider('Training / inference per month', hours, 720, 0, 1, 'hours', setHours)}
          {slider('Runtime in detected hotspots', share, 100, 0, 1, '%', setShare)}
        </section>
        <section className="panel roi-result">
          <div className="section-title">
            <Sparkles size={18} />
            <h3>Projected monthly savings</h3>
            <span className="pro">PRO</span>
          </div>
          <div className="roi-value">
            ${format(Math.round(low))} – ${format(Math.round(high))}
          </div>
          <p>USD per month in recoverable compute capacity</p>
          <div className="roi-details">
            <span>
              Allocated workload cost<b>${format(Math.round(base))}</b>
            </span>
            <span>
              Detected hotspots<b>{risks.length}</b>
            </span>
          </div>
          <small>
            30-day month. The model weights detected hotspots equally and applies the SDK’s local savings
            range to their assumed runtime share. Validate throughput on the target hardware.
          </small>
        </section>
      </div>
      <section className="panel">
        <div className="panel-head">
          <div className="section-title">
            <Gauge size={17} />
            <h3>Operator hotspots</h3>
            <span className="count">{risks.length}</span>
          </div>
        </div>
        {risks.map((r, i) => (
          <button key={i} className="hotspot" onClick={() => go('diff', id, r.path)}>
            <span className="metric-icon violet">
              <Cpu />
            </span>
            <span>
              <b>{riskNames[r.rule_id.split('.').pop()!] || r.rule_id}</b>
              <code>
                {r.path}:{r.line} · {r.rule_id}
              </code>
              <small>{r.optimization}</small>
            </span>
            <strong>
              {r.savings_pct.join('–')}%<small>local savings</small>
            </strong>
            <ArrowUpRight size={15} />
          </button>
        ))}
        {!risks.length && (
          <p className="empty">No supported performance patterns detected. Projected savings are zero.</p>
        )}
      </section>
    </>
  )
}
