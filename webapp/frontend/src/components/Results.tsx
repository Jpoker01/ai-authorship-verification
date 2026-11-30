import { useEffect, useState } from "react";

import type { PredictionResponse } from '../services/api';

interface ResultsSectionProperties {
  result: PredictionResponse;
}

//convert a value between 0 and 1 to a percentage text
function toPercentage(value: number, decimals: number) {
  return (value * 100).toFixed(decimals);
}

//the ring is drawn in a square of 160 units, its line is 18 units wide and stays inside the square
const RING_SIZE = 160;
const RING_WIDTH = 18;
const RING_RADIUS = (RING_SIZE - RING_WIDTH) / 2 - 1;

//show the decision of the model, its score and the test results of the model
export function Results({ result }: ResultsSectionProperties) {
  const score = result.score * 100;
  const resultText = result.same_author ? 'Same author' : 'Different authors';
  const ringClass = result.same_author ? 'stroke-success' : 'stroke-destructive';
  //a score that rounds to 100.0 would read as certainty, so the shown number stops at 99.9
  const shownScore = Math.min(score, 99.9).toFixed(1);

  const [animatedScore, setAnimatedScore] = useState(0);
  useEffect(() => {
    // start animation after mount
    requestAnimationFrame(() => {
      setAnimatedScore(score);
    });
  }, [score]);
  return (
    <div id="results-section" tabIndex={-1} className="mt-10 scroll-mt-24 rounded-[20px] border border-border bg-card p-8 outline-none">
      <div className="flex flex-col items-start gap-6 sm:flex-row sm:items-center sm:gap-9">
        <div className="relative h-40 w-40 shrink-0">
          {/*the drawing is turned so that the line starts at the top*/}
          <svg viewBox={`0 0 ${RING_SIZE} ${RING_SIZE}`} fill="none" aria-hidden="true" className="h-full w-full -rotate-90">
            <circle cx={RING_SIZE / 2} cy={RING_SIZE / 2} r={RING_RADIUS} strokeWidth={RING_WIDTH} className="stroke-muted" />
            {/*pathLength makes the circle 100 units long, so the length of the line is the score itself;
               the line waits until the card is more than half uncovered*/}
            <circle
              cx={RING_SIZE / 2}
              cy={RING_SIZE / 2}
              r={RING_RADIUS}
              strokeWidth={RING_WIDTH}
              strokeLinecap="round"
              pathLength={100}
              strokeDasharray={`${animatedScore} 100`}
              className={`transition-[stroke-dasharray] delay-[960ms] duration-1000 ease-out ${ringClass}`}
            />
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            {/*the digits are spaced apart, so the decimal point and the numbers do not run together*/}
            <p className="font-score text-[27px]/none font-bold tracking-[0.03em] text-foreground">
              {shownScore}
              <span className="ml-0.5 text-[19px] font-medium tracking-normal text-muted-foreground">%</span>
            </p>
            <p className="mt-1.5 font-score text-sm font-medium text-muted-foreground">model score</p>
          </div>
        </div>

        <div>
          <p className="text-[13px] font-medium text-muted-foreground">Result</p>
          <p className="mt-2 font-display text-3xl font-extrabold tracking-[-0.03em] text-foreground">{resultText}</p>
          <p className="mt-3 max-w-2xl text-sm leading-relaxed text-muted-foreground">
            The model decides "same author" when its score is over 50%.
          </p>
          <p className="mt-2 max-w-2xl text-sm leading-relaxed text-muted-foreground">
            Model: {result.model.name}. On the {result.model.test_pairs.toLocaleString('en-US')} text pairs of the PAN 2021
            fan-fiction test set
            it reached an F1 score of {toPercentage(result.model.test_f1, 2)}% and an accuracy
            of {toPercentage(result.model.test_accuracy, 2)}%, so the decision can be wrong.
          </p>
        </div>
      </div>
    </div>
  );
}