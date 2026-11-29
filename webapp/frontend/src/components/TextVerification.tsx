import { useEffect } from 'react';
import { MIN_CHAR_COUNT, MAX_CHAR_COUNT } from '../services/config';
import { TextField } from './TextField';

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

  //a file dropped next to a text field would otherwise be opened by the browser instead of the page
  useEffect(() => {
    const preventDefault = (event: DragEvent) => {
      //dragged text keeps the default behaviour, so it can still be dropped into a text area
      if (event.dataTransfer?.types.includes('Files')) event.preventDefault();
    };
    window.addEventListener('dragover', preventDefault);
    window.addEventListener('drop', preventDefault);
    return () => {
      window.removeEventListener('dragover', preventDefault);
      window.removeEventListener('drop', preventDefault);
    };
  }, []);

  return (
    <section id="verification-section" className="scroll-mt-16 pt-[var(--space-section-tight)]">
      <div className="mb-10 border-b border-border pb-5">
        <h2 className="font-nav text-4xl tracking-[0.06em] text-foreground md:text-5xl">Verify</h2>
      </div>
      <div className="seam-grid grid grid-cols-1 overflow-hidden rounded-xl lg:grid-cols-2">
        <TextField
          id="text1"
          label="Text A"
          placeholder="Paste the first text here or drop a file..."
          value={text1}
          onChange={onText1Change}
        />
        <TextField
          id="text2"
          label="Text B"
          placeholder="Paste the second text here or drop a file..."
          value={text2}
          onChange={onText2Change}
        />
      </div>
      <div className="mt-8 flex flex-wrap items-center justify-between gap-4">
        <p className="text-xs text-muted-foreground">
          English only · {MIN_CHAR_COUNT.toLocaleString()} - {MAX_CHAR_COUNT.toLocaleString()} characters each · .txt, .docx or .pdf (text layer only)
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
