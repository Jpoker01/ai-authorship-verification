import { useEffect } from 'react';
import { MIN_CHAR_COUNT, MAX_CHAR_COUNT } from '../services/config';
import { TextField } from './TextField';

//what a pair of texts has to meet, shown beside the heading on wide screens
const REQUIREMENTS = [
  { label: 'Language', value: 'English' },
  {
    label: 'Length',
    value: `${MIN_CHAR_COUNT.toLocaleString('en-US')} - ${MAX_CHAR_COUNT.toLocaleString('en-US')}`,
  },
  { label: 'Files', value: '.txt, .docx or .pdf' },
];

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
      <div className="mb-10 flex items-baseline justify-between gap-10 border-b border-border pb-5">
        <h2 className="font-display text-3xl font-black tracking-[-0.03em] text-foreground">Compare texts</h2>
        <dl className="hidden items-baseline gap-9 lg:flex">
          {REQUIREMENTS.map((requirement) => (
            <div key={requirement.label} className="flex items-baseline gap-2.5">
              <dt className="text-[13px] text-muted-foreground">{requirement.label}</dt>
              <dd className="font-display text-[19px] font-extrabold tracking-[-0.03em] text-foreground">
                {requirement.value}
              </dd>
            </div>
          ))}
        </dl>
      </div>
      {/*on wide screens the items fill two rows column by column: the label rows on top, the fields under them*/}
      <div className="grid grid-cols-1 gap-y-3 lg:grid-flow-col lg:grid-cols-2 lg:grid-rows-[auto_auto]">
        <TextField
          id="text1"
          label="Text A"
          side="left"
          placeholder="Paste the first text here or drop a file..."
          value={text1}
          onChange={onText1Change}
        />
        <TextField
          id="text2"
          label="Text B"
          side="right"
          placeholder="Paste the second text here or drop a file..."
          value={text2}
          onChange={onText2Change}
        />
      </div>
      <div className="mt-8 flex justify-center">
        <button
          onClick={() => {
            onAnalyze();
          }}
          disabled={!canAnalyze}
          className="portfolio-control portfolio-action portfolio-primary inline-flex items-center justify-center gap-3 disabled:pointer-events-none disabled:opacity-30"
        >
          {isAnalyzing && (
            <span className="h-3.5 w-3.5 animate-spin rounded-full border border-current border-t-transparent" />
          )}
          {isAnalyzing ? 'Analyzing...' : 'Verify Authorship'}
        </button>
      </div>
    </section>
  );
}
