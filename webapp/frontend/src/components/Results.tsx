import { useEffect, useState } from "react";

interface ResultsSectionProperties {
  result: number;
}


//set the bar color and the result text based on the probability score
export function Results({ result }: ResultsSectionProperties) {
  const getResultColor = (score: number) => {
    if (score >= 70) return 'bg-success';
    if (score >= 50) return 'bg-warning';
    return 'bg-destructive';
  };

  const getResultText = (score: number) => {
    if (score >= 70) return 'High Probability - Likely Same Author';
    if (score >= 50) return 'Moderate Probability - Possibly Same Author';
    return 'Low Probability - Likely Different Author';
  };

  const [animatedResult, setAnimatedResult] = useState(0);
  useEffect(() => {
    // start animation after mount
    requestAnimationFrame(() => {
      setAnimatedResult(result);
    });
  }, [result]);
  return (
    <div id="results-section" className="animate-fade-up mt-10 scroll-mt-24 rounded border border-border bg-card p-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-[11px] font-medium text-muted-foreground">Result</p>
          <p className="mt-3 text-xl font-semibold text-foreground">{getResultText(result)}</p>
        </div>
        <p className="text-6xl font-extrabold tracking-tight text-foreground">
          {result}
          <span className="font-light text-muted-foreground">%</span>
        </p>
      </div>

      <div className="mt-8 h-1.5 w-full bg-muted">
        <div
          className={`h-full ${getResultColor(result)} transition-all duration-1000 ease-out`}
          style={{ width: `${animatedResult}%` }}
        />
      </div>
      {/*each label sits at its real position on the bar*/}
      <div className="relative mt-2 h-4 text-[11px] tabular-nums text-subtle-foreground">
        <span className="absolute left-0">0</span>
        <span className="absolute left-1/2 -translate-x-1/2">50</span>
        <span className="absolute left-[70%] -translate-x-1/2">70</span>
        <span className="absolute right-0">100</span>
      </div>

      <p className="mt-6 max-w-2xl text-sm leading-relaxed text-muted-foreground">
        Based on stylometric analysis of the provided texts, this score indicates the probability of both texts being authored by the same individual.
      </p>
    </div>
  );
}
