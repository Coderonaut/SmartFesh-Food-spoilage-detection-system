import React, { useState } from 'react';
import { Check, Copy, Download, ExternalLink } from 'lucide-react';
import { REPO_FILES } from '../data/repoTemplates';

interface ChecklistItem {
  id: string;
  phase: string;
  title: string;
  detail: string;
}

const CHECKLIST_ITEMS: ChecklistItem[] = [
  {
    id: 'p0-repo',
    phase: 'Phase 0',
    title: 'Create public repository Coderonaut/SmartFresh on GitHub',
    detail: 'Commit .gitignore, requirements.txt, and starter README.md.',
  },
  {
    id: 'p0-ino',
    phase: 'Phase 0',
    title: 'Upload mq135_serial_bridge.ino to Arduino UNO',
    detail: 'Verify 16x2 I2C LCD, LEDs, polite buzzer, and 9600 baud CSV stream.',
  },
  {
    id: 'p0-trials',
    phase: 'Phase 0',
    title: 'Record real baseline + banana stage trials (Fresh / Ripe / Spoiled)',
    detail: 'Log controlled trials via Monitor tab or src/serial_logger.py.',
  },
  {
    id: 'p1-eda',
    phase: 'Phase 1',
    title: 'Inspect gas curves & baseline deltas in Gas ML EDA',
    detail: 'Verify warm-up drift exclusion and rolling mean smoothing.',
  },
  {
    id: 'p2-gas',
    phase: 'Phase 2',
    title: 'Train Decision Tree & Random Forest on real gas trials',
    detail: 'Use trial-aware split and inspect confusion matrix + decision rules.',
  },
  {
    id: 'p3-vision',
    phase: 'Phase 3',
    title: 'Run HSV segmentation & classifier on FreshGuard-AI + webcam photos',
    detail: 'Verify lighting stability and inspect visual feature importances.',
  },
  {
    id: 'p4-fusion',
    phase: 'Phase 4',
    title: 'Test Multimodal Fusion & Arduino closed-loop feedback',
    detail: 'Verify room-air recalibration button and exhibition disclaimers for Dec 16.',
  },
];

interface RepoTabProps {
  completedSteps: string[];
  onToggleStep: (id: string) => void;
}

export const RepoTab: React.FC<RepoTabProps> = ({ completedSteps, onToggleStep }) => {
  const [selectedPath, setSelectedPath] = useState(REPO_FILES[0].path);
  const [copied, setCopied] = useState(false);

  const activeFile = REPO_FILES.find((f) => f.path === selectedPath) || REPO_FILES[0];

  const handleCopy = async () => {
    await navigator.clipboard.writeText(activeFile.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownload = () => {
    const filename = activeFile.path.split('/').pop() || 'file.txt';
    const blob = new Blob([activeFile.content], { type: 'text/plain;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {/* Phase Progress Checklist */}
      <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Science Fest 2026 Build & Learning Checklist
            </h2>
            <p className="text-xs text-slate-500">
              Target Exhibition Date: Dec 16, 2026 · Progress persisted locally ({completedSteps.length}/{CHECKLIST_ITEMS.length} completed)
            </p>
          </div>
          <a
            href="https://github.com/Coderonaut"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-cyan-800 hover:underline"
          >
            github.com/Coderonaut
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {CHECKLIST_ITEMS.map((item) => {
            const done = completedSteps.includes(item.id);
            return (
              <label
                key={item.id}
                className={`flex items-start gap-3 p-3 rounded border cursor-pointer transition-colors ${
                  done
                    ? 'bg-slate-50 border-slate-200 text-slate-500'
                    : 'bg-white border-slate-200 hover:border-slate-300'
                }`}
              >
                <input
                  type="checkbox"
                  checked={done}
                  onChange={() => onToggleStep(item.id)}
                  className="mt-0.5 rounded border-slate-300 text-cyan-700"
                />
                <div className="min-w-0">
                  <div className="text-xs font-medium text-slate-900">
                    <span className="font-mono text-cyan-800 mr-1.5">{item.phase}</span>
                    <span className={done ? 'line-through text-slate-500' : ''}>{item.title}</span>
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">{item.detail}</div>
                </div>
              </label>
            );
          })}
        </div>
      </section>

      {/* Repository Code Explorer */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-md p-4 space-y-2">
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-500 px-2 pb-1">
            SmartFresh Repository Files
          </div>
          <div className="space-y-1">
            {REPO_FILES.map((file) => {
              const active = file.path === activeFile.path;
              return (
                <button
                  key={file.path}
                  type="button"
                  onClick={() => setSelectedPath(file.path)}
                  className={`w-full text-left px-3 py-2 rounded text-xs transition-colors ${
                    active
                      ? 'bg-slate-900 text-white'
                      : 'text-slate-700 hover:bg-slate-100'
                  }`}
                >
                  <div className="font-mono truncate">{file.path}</div>
                  <div
                    className={`text-[11px] mt-0.5 ${
                      active ? 'text-slate-300' : 'text-slate-500'
                    }`}
                  >
                    {file.phase}
                  </div>
                </button>
              );
            })}
          </div>
        </aside>

        <div className="lg:col-span-8 bg-white border border-slate-200 rounded-md overflow-hidden flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-200 bg-slate-50">
            <div className="min-w-0">
              <div className="text-xs font-mono font-semibold text-slate-900 truncate">
                {activeFile.path}
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">{activeFile.summary}</div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-100 rounded transition-colors"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-cyan-700" /> : <Copy className="w-3.5 h-3.5" />}
                {copied ? 'Copied' : 'Copy'}
              </button>
              <button
                type="button"
                onClick={handleDownload}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded transition-colors"
              >
                <Download className="w-3.5 h-3.5" />
                Download
              </button>
            </div>
          </div>
          <pre className="p-4 text-xs font-mono text-slate-100 bg-slate-950 overflow-x-auto max-h-[540px] leading-relaxed">
            <code>{activeFile.content}</code>
          </pre>
        </div>
      </section>
    </div>
  );
};
