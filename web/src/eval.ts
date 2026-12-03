import { engine, noulQuestion } from './engine';
import { PRESETS, isCorrect, type Preset } from './presets';

export function inputFor(p: Preset) {
  return {
    context: p.context,
    choices: p.choices,
    question: p.kind === 'noul' ? noulQuestion(p.question, p.criteria) : p.question,
  };
}

/** Dev-only: score every demo preset with the loaded in-browser model. */
export async function runEval(modelUrl: string) {
  await engine.load(modelUrl, () => {});
  const rows = [];
  for (const p of PRESETS) {
    const r = await engine.decide(inputFor(p));
    const top = r.probs.indexOf(Math.max(...r.probs));
    rows.push({
      id: p.id,
      kind: p.kind,
      correct: isCorrect(p, r.probs),
      top: p.choices[top],
      topP: +(r.probs[top] * 100).toFixed(1),
      pTrue: p.kind === 'noul' ? +(r.probs[1] * 100).toFixed(1) : undefined,
      expected: p.note,
      probs: r.probs.map((x) => +(x * 100).toFixed(1)),
    });
  }
  return rows;
}
