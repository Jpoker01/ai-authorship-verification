import { MIN_CHAR_COUNT, MAX_CHAR_COUNT } from '../services/config';

interface TextVerificationProperties{
  text1: string;
  text2: string;
  onText1Change: (text: string) => void;
  onText2Change: (text: string) => void;
  isAnalyzing: boolean;
  onAnalyze: () => void;
}

export function TextVerification({
  text1,
  text2,
  onText1Change,
  onText2Change,
  isAnalyzing,
  onAnalyze
}: TextVerificationProperties) {
  const text1Length = text1.trim().length;
  const text2Length = text2.trim().length;

  // Check if texts meet the requirements
  const isText1Valid = text1Length >= MIN_CHAR_COUNT && text1Length <= MAX_CHAR_COUNT;
  const isText2Valid = text2Length >= MIN_CHAR_COUNT && text2Length <= MAX_CHAR_COUNT;
  const canAnalyze = isText1Valid && isText2Valid && !isAnalyzing;

  const getCharCountClass = (length: number) => {
    if (length === 0) return 'text-muted-foreground';
    if (length < MIN_CHAR_COUNT || length > MAX_CHAR_COUNT) return 'text-destructive';
    return 'text-success';
  };

  const getCharCountMessage = (length: number) => {
    if (length === 0) {
      return `min ${MIN_CHAR_COUNT.toLocaleString()} · max ${MAX_CHAR_COUNT.toLocaleString()}`;
    }
    if (length < MIN_CHAR_COUNT) {
      return `${length.toLocaleString()} / ${MIN_CHAR_COUNT.toLocaleString()}`;
    }
    if (length > MAX_CHAR_COUNT) {
      return `${length.toLocaleString()} / ${MAX_CHAR_COUNT.toLocaleString()}`;
    }
    return `${length.toLocaleString()} ✓`;
  };

  return (
    <section id="verification-section" className="scroll-mt-16 pt-[var(--space-section-tight)]">
      <div className="mb-10 border-b border-border pb-5">
        <h2 className="font-nav text-4xl tracking-[0.06em] text-foreground md:text-5xl">Verify</h2>
      </div>
      <div className="seam-grid grid grid-cols-1 overflow-hidden rounded-xl lg:grid-cols-2">
        <div className="portfolio-field seam-cell flex flex-col p-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <label htmlFor="text1" className="text-xs font-medium text-foreground">
              Text A
            </label>
            <span className={`text-xs tabular-nums ${getCharCountClass(text1Length)}`}>
              {getCharCountMessage(text1Length)}
            </span>
          </div>
          <textarea
            id="text1"
            value={text1}
            onChange={(e) => onText1Change(e.target.value)}
            placeholder="Paste the first text here..."
            className="h-80 w-full resize-none bg-transparent text-[15px] leading-relaxed text-foreground placeholder:text-subtle-foreground"
          />
        </div>

        <div className="portfolio-field seam-cell flex flex-col p-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <label htmlFor="text2" className="text-xs font-medium text-foreground">
              Text B
            </label>
            <span className={`text-xs tabular-nums ${getCharCountClass(text2Length)}`}>
              {getCharCountMessage(text2Length)}
            </span>
          </div>
          <textarea
            id="text2"
            value={text2}
            onChange={(e) => onText2Change(e.target.value)}
            placeholder="Paste the second text here..."
            className="h-80 w-full resize-none bg-transparent text-[15px] leading-relaxed text-foreground placeholder:text-subtle-foreground"
          />
        </div>
      </div>

      <div className="mt-8 flex flex-wrap items-center justify-between gap-4">
        <p className="text-xs text-muted-foreground">
          English only · {MIN_CHAR_COUNT.toLocaleString()} - {MAX_CHAR_COUNT.toLocaleString()} characters each
        </p>
        <button
          onClick={() => {
            onAnalyze();
          }}
          disabled={!canAnalyze}
          className="portfolio-control portfolio-action inline-flex items-center justify-center gap-3 text-foreground transition-colors hover:text-muted-foreground disabled:pointer-events-none disabled:opacity-30"
        >
          {isAnalyzing && (
            <span className="h-3.5 w-3.5 animate-spin rounded-full border border-foreground border-t-transparent" />
          )}
          {isAnalyzing ? 'Analyzing...' : 'Verify Authorship'}
        </button>
      </div>
    </section>
  );
}
