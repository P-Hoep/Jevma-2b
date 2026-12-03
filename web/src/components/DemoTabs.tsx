import { useState } from 'react';
import Playground from './Playground';
import BlockEscape from './BlockEscape';

type Tab = 'playground' | 'game';

const TABS: { id: Tab; title: string; sub: string }[] = [
  { id: 'playground', title: 'Playground', sub: 'Ask your own decisions' },
  { id: 'game', title: 'Block Escape', sub: 'Watch the model solve a puzzle' },
];

/**
 * Switches between the playground and the game. Only the active tab is mounted, so the two never run inference at
 * the same time (switching away stops the game); the model itself is loaded once and shared.
 */
export default function DemoTabs() {
  const [tab, setTab] = useState<Tab>('playground');
  return (
    <div className="demo-tabs">
      <div className="big-tabs" role="tablist" aria-label="Demo mode">
        {TABS.map((t) => (
          <button key={t.id} role="tab" aria-selected={tab === t.id} className={tab === t.id ? 'on' : ''} onClick={() => setTab(t.id)}>
            <span className="big-tab-title">{t.title}</span>
            <span className="big-tab-sub">{t.sub}</span>
          </button>
        ))}
      </div>
      {tab === 'playground' ? <Playground /> : <BlockEscape />}
    </div>
  );
}
