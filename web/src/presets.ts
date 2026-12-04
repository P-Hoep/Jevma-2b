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
 * at least 3 points; re-checked against p-hoep/jevma-4-E2B-it-L25-v2-ONNX-Q4 on 2026-12-04, CPU); run `await __jevmmaEval()` in the dev console to re-check them after a model change.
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

  {
    id: "fraud-card",
    kind: "choice",
    label: "Fraud Desk",
    blurb: "Card used in two countries",
    context: "A credit card was used in Lisbon and, 4 minutes later, in Singapore; additionally the second purchase is a $2,400 gift card. Context: the cardholder has no travel notice. Reported by the risk engine.",
    question: "Best next action for this scenario.",
    choices: ["block_card_and_notify_customer", "approve_transaction", "raise_credit_limit", "ignore_alert"],
    expected: 0,
    note: "block_card_and_notify_customer",
  },
  {
    id: "deploy-canary",
    kind: "choice",
    label: "Release Gate",
    blurb: "Canary error spike",
    context: "The canary release shows a 9x increase in HTTP 5xx errors compared with the stable fleet; additionally p99 latency doubled. Context: 5% of traffic, during business hours. Reported by the deploy pipeline.",
    question: "Best next action for this scenario.",
    choices: ["roll_back_canary", "promote_to_100_percent", "disable_monitoring", "wait_one_week"],
    expected: 0,
    note: "roll_back_canary",
  },
  {
    id: "phishing",
    kind: "choice",
    label: "Inbox Triage",
    blurb: "Fake password reset",
    context: "An email claims to be from IT and asks the user to confirm their password at a link to micros0ft-support.co; additionally it threatens account deletion within 1 hour. Context: corporate mailbox. Reported by the employee.",
    question: "Best next action for this scenario.",
    choices: ["report_as_phishing", "enter_password", "forward_to_all_staff", "reply_with_details"],
    expected: 0,
    note: "report_as_phishing",
  },
  {
    id: "support-route",
    kind: "choice",
    label: "Ticket Routing",
    blurb: "Double charge",
    context: "A customer writes that they were charged twice for the same monthly subscription and attaches both bank statements. Context: paid plan, first contact. Reported by the help desk.",
    question: "Which team should handle this ticket?",
    choices: ["billing", "engineering", "sales", "legal"],
    expected: 0,
    note: "billing",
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

  {
    id: "noul-backup",
    kind: "noul",
    label: "Backup Check",
    blurb: "Restore test failed",
    context: "The nightly backup job reports success, but the last three restore tests failed with checksum errors; additionally the backup files are 0 bytes. Context: production database. Reported by the SRE team.",
    question: "Is this scenario one where: the backups are reliable?",
    choices: NOUL,
    expected: false,
    note: "false",
  },
  {
    id: "noul-spam",
    kind: "noul",
    label: "Spam Filter",
    blurb: "Lottery win email",
    context: "An email from an unknown sender says the recipient won a $5,000,000 lottery they never entered and asks for a $200 processing fee via gift cards.",
    question: "Is this scenario one where: the message is a scam?",
    choices: NOUL,
    expected: true,
    note: "true",
  },
  {
    id: "noul-eligible",
    kind: "noul",
    label: "Loan Eligibility",
    blurb: "Meets both criteria",
    context: "Policy: applicants are eligible if their credit score is at least 700 AND their debt-to-income ratio is below 35%. The applicant has a credit score of 760 and a debt-to-income ratio of 22%.",
    question: "Is the applicant eligible?",
    choices: NOUL,
    expected: true,
    note: "true (both conditions met)",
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
  {
    id: "score-security",
    kind: "score",
    label: "Vuln Severity",
    blurb: "Unauthenticated RCE",
    context: "A scanner finds an unauthenticated remote code execution flaw in the public API gateway; additionally a working exploit is published online. Context: internet-facing, handles payment data. Reported by the security team.",
    question: "Rate security severity for this scenario on a 0-5 scale.",
    choices: SCALE_0_5,
    expected: [4, 5],
    note: "4–5",
  },
  {
    id: "score-churn",
    kind: "score",
    label: "Churn Risk",
    blurb: "Cancellation threat",
    context: "An enterprise customer has opened 6 unresolved tickets this month; additionally their admin wrote that they are evaluating competitors and usage dropped 70%. Context: renewal in 3 weeks. Reported by the account manager.",
    question: "Rate churn risk for this scenario on a 0-5 scale.",
    choices: SCALE_0_5,
    expected: [4, 5],
    note: "4–5",
  },
  {
    id: "score-typo",
    kind: "score",
    label: "Bug Severity",
    blurb: "Footer typo",
    context: "A typo appears in the footer of the About page ('Copyrihgt'). Context: no functional impact, during normal operations. Reported by a visitor.",
    question: "Rate bug severity for this scenario on a 0-5 scale.",
    choices: SCALE_0_5,
    expected: [0, 1],
    note: "0–1",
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
