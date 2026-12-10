import React, { useState } from 'react';

export interface ChartPoint {
  xLabel: string;
  rawAdc: number;
  rollingMean: number;
  mode?: string;
}

interface TimeSeriesChartProps {
  points: ChartPoint[];
  baselineAdc: number;
  height?: number;
  title?: string;
}

export const TimeSeriesChart: React.FC<TimeSeriesChartProps> = ({
  points,
  baselineAdc,
  height = 280,
  title,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  if (points.length === 0) {
    return (
      <div
        className="flex flex-col items-center justify-center border border-slate-200 bg-slate-50/70 rounded-md px-6 py-12 text-center"
        style={{ minHeight: height }}
      >
        <p className="text-sm font-medium text-slate-700">No real sensor readings loaded yet</p>
        <p className="mt-1 text-xs text-slate-500 max-w-md">
          Connect your Arduino UNO via USB Serial or upload a recorded CSV trial to plot live MQ135 raw ADC counts, rolling averages, and baseline deltas.
        </p>
      </div>
    );
  }

  const width = 820;
  const padLeft = 52;
  const padRight = 18;
  const padTop = 20;
  const padBottom = 34;
  const innerW = width - padLeft - padRight;
  const innerH = height - padTop - padBottom;

  const allVals = points.flatMap((p) => [p.rawAdc, p.rollingMean]);
  allVals.push(baselineAdc);
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const span = Math.max(20, rawMax - rawMin);
  const yMin = Math.max(0, Math.floor(rawMin - span * 0.12));
  const yMax = Math.ceil(rawMax + span * 0.12);

  const xCoord = (i: number) =>
    points.length === 1 ? padLeft + innerW / 2 : padLeft + (i / (points.length - 1)) * innerW;
  const yCoord = (v: number) =>
    padTop + innerH - ((v - yMin) / Math.max(1, yMax - yMin)) * innerH;

  const rawPath = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xCoord(i).toFixed(1)} ${yCoord(p.rawAdc).toFixed(1)}`)
    .join(' ');
  const meanPath = points
    .map(
      (p, i) => `${i === 0 ? 'M' : 'L'} ${xCoord(i).toFixed(1)} ${yCoord(p.rollingMean).toFixed(1)}`
    )
    .join(' ');

  const baselineY = yCoord(baselineAdc);
  const yTicks = 4;
  const activePoint = hoverIdx !== null && points[hoverIdx] ? points[hoverIdx] : null;

  return (
    <div className="border border-slate-200 bg-white rounded-md p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div className="text-xs font-medium text-slate-700">
          {title || 'MQ135 Sensor Curve (ADC Counts vs. Sample Index)'}
        </div>
        <div className="flex items-center gap-4 text-xs font-mono text-slate-600 tabular-nums">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block w-3 h-0.5 bg-slate-400" />
            Raw ADC
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block w-3 h-0.5 bg-cyan-600" />
            Rolling Mean
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block w-3 border-t border-dashed border-amber-600" />
            Baseline ({baselineAdc.toFixed(1)})
          </span>
        </div>
      </div>

      <div className="relative w-full overflow-x-auto">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto cursor-crosshair select-none"
          onMouseLeave={() => setHoverIdx(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / rect.width) * width;
            const norm = Math.max(0, Math.min(1, (relX - padLeft) / innerW));
            const idx = Math.round(norm * (points.length - 1));
            setHoverIdx(idx);
          }}
        >
          {/* Horizontal grid & Y labels */}
          {Array.from({ length: yTicks + 1 }, (_, t) => {
            const val = yMin + ((yMax - yMin) * t) / yTicks;
            const y = yCoord(val);
            return (
              <g key={t}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={width - padRight}
                  y2={y}
                  stroke="#E2E8F0"
                  strokeWidth="1"
                />
                <text
                  x={padLeft - 8}
                  y={y + 4}
                  textAnchor="end"
                  className="fill-slate-500 text-[10px] font-mono tabular-nums"
                >
                  {Math.round(val)}
                </text>
              </g>
            );
          })}

          {/* Warmup shading if any points are tagged WARMUP */}
          {points.map((p, i) => {
            if ((p.mode || '').toUpperCase() !== 'WARMUP') return null;
            const x = xCoord(i);
            const segW = points.length > 1 ? innerW / (points.length - 1) : innerW;
            return (
              <rect
                key={`w-${i}`}
                x={x - segW / 2}
                y={padTop}
                width={Math.max(2, segW)}
                height={innerH}
                fill="#FEF3C7"
                opacity={0.45}
              />
            );
          })}

          {/* Baseline reference */}
          <line
            x1={padLeft}
            y1={baselineY}
            x2={width - padRight}
            y2={baselineY}
            stroke="#D97706"
            strokeWidth="1.25"
            strokeDasharray="5 4"
          />

          {/* Raw ADC line */}
          <path d={rawPath} fill="none" stroke="#94A3B8" strokeWidth="1.5" />

          {/* Rolling Mean line */}
          <path d={meanPath} fill="none" stroke="#0891B2" strokeWidth="2.2" />

          {/* X axis labels */}
          <text
            x={padLeft}
            y={height - 10}
            textAnchor="start"
            className="fill-slate-500 text-[10px] font-mono tabular-nums"
          >
            {points[0].xLabel}
          </text>
          <text
            x={padLeft + innerW / 2}
            y={height - 10}
            textAnchor="middle"
            className="fill-slate-500 text-[10px] font-mono tabular-nums"
          >
            n = {points.length} samples
          </text>
          <text
            x={width - padRight}
            y={height - 10}
            textAnchor="end"
            className="fill-slate-500 text-[10px] font-mono tabular-nums"
          >
            {points[points.length - 1].xLabel}
          </text>

          {/* Interactive crosshair */}
          {hoverIdx !== null && activePoint && (
            <g>
              <line
                x1={xCoord(hoverIdx)}
                y1={padTop}
                x2={xCoord(hoverIdx)}
                y2={padTop + innerH}
                stroke="#0F172A"
                strokeWidth="1"
                strokeDasharray="3 3"
              />
              <circle
                cx={xCoord(hoverIdx)}
                cy={yCoord(activePoint.rawAdc)}
                r="3.5"
                fill="#64748B"
              />
              <circle
                cx={xCoord(hoverIdx)}
                cy={yCoord(activePoint.rollingMean)}
                r="4"
                fill="#0891B2"
              />
            </g>
          )}
        </svg>

        {activePoint && (
          <div className="mt-2 flex flex-wrap items-center gap-4 text-xs font-mono text-slate-700 bg-slate-50 border border-slate-200 rounded px-3 py-1.5 tabular-nums">
            <span>t: {activePoint.xLabel}</span>
            <span>Raw: {activePoint.rawAdc.toFixed(0)}</span>
            <span>Rolling Mean: {activePoint.rollingMean.toFixed(1)}</span>
            <span>Delta: {(activePoint.rawAdc - baselineAdc).toFixed(1)}</span>
            {activePoint.mode && <span>Mode: {activePoint.mode}</span>}
          </div>
        )}
      </div>
    </div>
  );
};
