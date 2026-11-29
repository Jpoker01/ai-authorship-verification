import { useEffect, useState } from "react";

import type { PredictionResponse } from '../services/api';

interface ResultsSectionProperties {
  result: PredictionResponse;
}

//convert a value between 0 and 1 to a percentage text
function toPercentage(value: number, decimals: number) {
  return (value * 100).toFixed(decimals);
}

//show the decision of the model, its score and the test results of the model
export function Results({ result }: ResultsSectionProperties) {
  const score = result.score * 100;
  const resultText = result.same_author ? 'Same author' : 'Different authors';

  const [animatedScore, setAnimatedScore] = useState(0);
  useEffect(() => {
    // start animation after mount
    requestAnimationFrame(() => {
      setAnimatedScore(score);
    });
  }, [score]);
  return (
    <div id="results-section" className="animate-fade-up mt-10 scroll-mt-24 rounded-[20px] border border-border bg-card p-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-[13px] font-medium text-muted-foreground">Result</p>
          <p className="mt-2 font-display text-3xl font-extrabold tracking-[-0.03em] text-foreground">{resultText}</p>
        </div>
        <div className="text-right">
          <p className="text-[13px] font-medium text-muted-foreground">Model score</p>
          <p className="mt-1 font-display text-7xl font-extrabold tracking-[-0.03em] text-foreground">
            {toPercentage(result.score, 1)}
            <span className="font-light text-muted-foreground">%</span>
          </p>
        </div>
      </div>

      <div className="mt-8 h-2 w-full bg-muted">
        <div
          className="h-full bg-accent transition-all duration-1000 ease-out"
          style={{ width: `${animatedScore}%` }}
        />
      </div>
      {/*50 is the only line the model decides on*/}
      <div className="relative mt-2 h-4 text-xs tabular-nums text-subtle-foreground">
        <span className="absolute left-0">0</span>
        <span className="absolute left-1/2 -translate-x-1/2">50</span>
        <span className="absolute right-0">100</span>
      </div>

      <p className="mt-6 max-w-2xl text-sm leading-relaxed text-muted-foreground">
        The model decides "same author" when its score is over 50%.
      </p>
      <p className="mt-2 max-w-2xl text-sm leading-relaxed text-muted-foreground">
        Model: {result.model.name}. On the {result.model.test_pairs.toLocaleString('en-US')} text pairs of the test set
        it reached an F1 score of {toPercentage(result.model.test_f1, 2)}% and an accuracy
        of {toPercentage(result.model.test_accuracy, 2)}%, so the decision can be wrong.
      </p>
    </div>
  );
}