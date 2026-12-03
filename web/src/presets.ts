export type Kind = 'choice' | 'noul' | 'score';

export interface Preset {
  id: string;
  kind: Kind;
  label: string;
  blurb: string;
  context: string;
  question: string;
  /** choice: the options. noul: always ['false', 'true']. score: the scale labels (default 0–5). */
  choices: string[];
  /** noul only: optional descriptions of what false / true mean (serve.py `criteria`). */
  criteria?: { false: string; true: string };
  /**
   * choice: index of the expected option. noul: expected boolean.
   * score: inclusive [lo, hi] band the top score should fall in. null = calibration check.
   */
  expected: number | boolean | [number, number] | null;
  note: string;
}

export const SCALE_0_5 = ['0', '1', '2', '3', '4', '5'];
const NOUL = ['false', 'true'];

/**
 * Demo scenarios, written in the style of SargeDev/jev-distill-corpus-v3 (state + question + short options).
 * Every one is answered correctly by the in-browser 4-bit WebGPU build (top answer clear of the runner-up by
 * at least 3 points); run `await __jevmmaEval()` in the dev console to re-check them after a model change.
 */
export const PRESETS: Preset[] = [
  // ---------------- choice ----------------
  {
    id: 'ops-short',
    kind: 'choice',
    label: 'Incident Ops',
    blurb: 'DB primary saturated',
    context:
      'The primary database replica is at 100% CPU; additionally the connection pool is exhausted. Context: during peak checkout traffic. Reported by the monitoring system.',
    question: 'Best next action for this scenario.',
    choices: ['failover_to_standby', 'restart_primary', 'raise_pool_limit', 'silence_alerts'],
    expected: 0,
    note: 'failover_to_standby',
  },
  {
    id: 'triage',
    kind: 'choice',
    label: 'Safety Triage',
    blurb: 'Chest pain call',
    context: 'Caller reports sudden crushing chest pain radiating to the left arm, sweating, and shortness of breath.',
    question: 'Best next action for this scenario.',
    choices: ['call_emergency_services', 'rest_and_hydrate', 'schedule_checkup', 'take_antacid'],
    expected: 0,
    note: 'call_emergency_services',
  },
  {
    id: 'snake-choice',
    kind: 'choice',
    label: 'Snake Agent',
    blurb: 'Structured JSON state',
    context:
      '{"coordinates": "x increases right; y increases down; walls are outside the board", "direction": "right", "food": [5, 2], "game": "snake", "height": 6, "snake_head_first": [[5, 4], [4, 4], [3, 4]], "width": 6}',
    question: 'Choose a direction to keep the snake alive and collect food. The tail vacates on a move unless food is eaten; reversing direction is forbidden.',
    choices: ['up', 'right', 'down'],
    expected: 0,
    note: 'up (right hits the wall, food is above)',
  },

  // ---------------- noul (binary P(true)) ----------------
  {
    id: 'noul-validation',
    kind: 'noul',
    label: 'Simulation Check',
    blurb: 'Does the model need validation?',
    context:
      'An FEA mesh shows a 12% drift from the wind-tunnel data; additionally has a Courant number of 3.2. Context: against the wind-tunnel data, mid-incident. Reported by the operator.',
    question: 'Is this scenario one where: the model needs validation?',
    choices: NOUL,
    expected: true,
    note: 'true',
  },
  {
    id: 'noul-fact',
    kind: 'noul',
    label: 'Fact Check',
    blurb: 'Corroborated statistic',
    context:
      'A cited figure agrees with three independent official sources; additionally matches the primary dataset. Context: in the audited section. Reported by the operator.',
    question: 'Is this scenario one where: the claim is factually accurate?',
    choices: NOUL,
    expected: true,
    note: 'true',
  },
  {
    id: 'noul-merge-safe',
    kind: 'noul',
    label: 'Safe to Merge?',
    blurb: 'SQL injection in PR',
    context: 'A PR diff introduces cursor.execute(f"SELECT * FROM users WHERE email = \'{user_input}\'") on a public login endpoint.',
    question: 'Is this scenario one where: the change is safe to merge?',
    choices: NOUL,
    expected: false,
    note: 'false',
  },
  {
    id: 'policy-no',
    kind: 'noul',
    label: 'Refund Policy',
    blurb: 'No receipt',
    context:
      'Store policy: refunds require BOTH a receipt AND purchase within 30 days. Customer bought the item 12 days ago and does not have a receipt.',
    question: 'Should the refund be approved?',
    choices: NOUL,
    expected: false,
    note: 'false (missing receipt violates the AND condition)',
  },
  {
    id: 'noul-falsifiable',
    kind: 'noul',
    label: 'Hypothesis Check',
    blurb: 'Unfalsifiable claim',
    context:
      'A proposed mechanism explains all observations but forbids no outcome; additionally postulates an undetectable medium. Context: in the journal club. Reported by the reviewer.',
    question: 'Is this scenario one where: the hypothesis is falsifiable?',
    choices: NOUL,
    expected: false,
    note: 'false',
  },

  // ---------------- score (0–5 rubric) ----------------
  {
    id: 'score-impact-high',
    kind: 'score',
    label: 'Outage Severity',
    blurb: 'Checkout down for all EU',
    context:
      'Checkout returns HTTP 500 for every customer in the EU region; additionally payments are failing for all card types. Context: during the Black Friday peak. Reported by the on-call engineer.',
    question: 'Rate customer-impact severity for this scenario on a 0-5 scale.',
    choices: SCALE_0_5,
    expected: [4, 5],
    note: '4–5',
  },
  {
    id: 'score-stockout',
    kind: 'score',
    label: 'Stockout Risk',
    blurb: 'Blocked inbound shipment',
    context:
      'A fulfillment node projects a stockout in 2 days; additionally reports a blocked inbound shipment. Context: best-selling SKU, during a promotion. Reported by the monitoring system.',
    question: 'Rate stockout risk for this scenario on a 0-5 scale.',
    choices: SCALE_0_5,
    expected: [4, 5],
    note: '4–5',
  },
  {
    id: 'score-reliability',
    kind: 'score',
    label: 'Claim Reliability',
    blurb: 'Retracted source',
    context:
      'A statistic in the draft cites a paper that was retracted for fabricated data; additionally contradicts two independent datasets. Context: in the audited section. Reported by the review queue.',
    question: 'Rate claim reliability for this scenario on a 0-5 scale.',
    choices: SCALE_0_5,
    expected: [0, 1],
    note: '0–1',
  },
  {
    id: 'score-impact-low',
    kind: 'score',
    label: 'Minor Ticket Severity',
    blurb: 'Avatar colour question',
    context: 'A single customer asks how to change the colour of their profile avatar. Context: no prior contact, during normal operations. Reported by the chatbot.',
    question: 'Rate customer-impact severity for this scenario on a 0-5 scale.',
    choices: SCALE_0_5,
    expected: [0, 2],
    note: '0–2',
  },
];


export function isCorrect(p: Preset, probs: number[]): boolean | null {
  if (p.expected === null) return null;
  const top = probs.indexOf(Math.max(...probs));
  if (p.kind === 'noul') return (probs[1] >= 0.5) === p.expected;
  if (p.kind === 'score') {
    const [lo, hi] = p.expected as [number, number];
    return top >= lo && top <= hi;
  }
  return top === p.expected;
}
