import { useState } from 'react';

export interface Series {
  key: string;
  name: string;
  short: string;
  color: string;
}

export interface Group {
  label: string;
  sub?: string;
  values: Record<string, number>;
}

interface Props {
  title: string;
  subtitle: string;
  series: readonly Series[];
  groups: Group[];
  max: number;
  ticks: number[];
  format: (v: number) => string;
}

/** Grouped vertical bar chart: one axis, legend + direct value labels, per-group hover tooltip. */
export default function GroupedBars({ title, subtitle, series, groups, max, ticks, format }: Props) {
  const [hover, setHover] = useState<number | null>(null);

  return (
    <figure className="chart">
      <figcaption className="chart-head">
        <div>
          <div className="chart-title">{title}</div>
          <div className="chart-sub">{subtitle}</div>
        </div>
        <ul className="legend">
          {series.map((s) => (
            <li key={s.key}>
              <span className="swatch" style={{ background: s.color }} />
              {s.name}
            </li>
          ))}
        </ul>
      </figcaption>

      <div className="plot">
        <div className="y-axis" aria-hidden>
          {ticks.map((t) => (
            <span key={t} style={{ bottom: `${(t / max) * 100}%` }}>
              {t}
            </span>
          ))}
        </div>
        <div className="plot-area">
          {ticks.map((t) => (
            <div key={t} className={`grid-line ${t === 0 ? 'base' : ''}`} style={{ bottom: `${(t / max) * 100}%` }} />
          ))}
          <div className="groups">
            {groups.map((g, gi) => (
              <div
                key={g.label}
                className={`group ${hover === gi ? 'hover' : ''}`}
                onMouseEnter={() => setHover(gi)}
                onMouseLeave={() => setHover(null)}
                onFocus={() => setHover(gi)}
                onBlur={() => setHover(null)}
                tabIndex={0}
                aria-label={`${g.label}: ${series.map((s) => `${s.short} ${format(g.values[s.key])}`).join(', ')}`}
              >
                <div className="bars">
                  {series.map((s) => {
                    const v = g.values[s.key];
                    return (
                      <div key={s.key} className="bar-col">
                        <span className="bar-val">{format(v)}</span>
                        <div className="bar" style={{ height: `${(v / max) * 100}%`, background: s.color }} />
                      </div>
                    );
                  })}
                </div>
                {hover === gi && (
                  <div className="tooltip" role="tooltip">
                    <div className="tooltip-title">
                      {g.label}
                      {g.sub && <span> · {g.sub}</span>}
                    </div>
                    {series.map((s) => (
                      <div key={s.key} className="tooltip-row">
                        <span className="swatch" style={{ background: s.color }} />
                        <span>{s.short}</span>
                        <span className="mono">{format(g.values[s.key])}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      </div>
      <div className="x-axis">
        {groups.map((g) => (
          <span key={g.label}>
            {g.label}
            {g.sub && <span className="faint"> · {g.sub}</span>}
          </span>
        ))}
      </div>
    </figure>
  );
}
