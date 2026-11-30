import { useRef, useState } from 'react';
import { Upload } from 'lucide-react';
import { MIN_CHAR_COUNT, MAX_CHAR_COUNT } from '../services/config';
import { FileLoadError, readTextFile } from '../services/fileText';

interface TextFieldProperties {
  id: string;
  label: string;
  //on wide screens the two fields join into one card, so each rounds only its outer side
  side: 'left' | 'right';
  placeholder: string;
  value: string;
  onChange: (text: string) => void;
}

//one text area that takes pasted text, a picked file or a dropped file
export function TextField({ id, label, side, placeholder, value, onChange }: TextFieldProperties) {
  const fileInput = useRef<HTMLInputElement>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const length = value.trim().length;

  const getCharCountClass = () => {
    if (length === 0) return 'text-muted-foreground';
    if (length < MIN_CHAR_COUNT || length > MAX_CHAR_COUNT) return 'text-destructive';
    return 'text-success';
  };

  const getMeterClass = () => {
    if (length < MIN_CHAR_COUNT || length > MAX_CHAR_COUNT) return 'bg-destructive';
    return 'bg-success';
  };

  const getCharCountMessage = () => {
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

  const loadFile = async (file: File) => {
    setLoadError(null);
    setIsLoading(true);
    try {
      const fileText = await readTextFile(file, MAX_CHAR_COUNT);
      //a further file is added after the text already in the field
      if (value.trim() === '') {
        onChange(fileText);
      } else {
        onChange(`${value.trimEnd()}\n\n${fileText}`);
      }
    } catch (error) {
      setLoadError(error instanceof FileLoadError ? error.message : 'The file could not be read.');
    } finally {
      setIsLoading(false);
    }
  };

  const handlePick = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    //reset, so picking the same file again fires the change event
    event.target.value = '';
    if (file) loadFile(file);
  };

  //only a dragged file counts, dragged text keeps the default behaviour of the text area
  const hasFiles = (event: React.DragEvent<HTMLDivElement>) => {
    return event.dataTransfer.types.includes('Files');
  };

  const handleDragOver = (event: React.DragEvent<HTMLDivElement>) => {
    if (!hasFiles(event)) return;
    //without this the browser refuses the drop
    event.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (event: React.DragEvent<HTMLDivElement>) => {
    //moving onto a child of the field fires dragleave too, only leaving the whole field counts
    if (event.currentTarget.contains(event.relatedTarget as Node | null)) return;
    setIsDragging(false);
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files[0];
    //a drop during loading would add its text to the old value and lose the loading file
    if (file && !isLoading) loadFile(file);
  };

  //the label row and the field are two children of the grid in the parent, so the two label rows share one line
  return (
    <>
      <div className={`flex flex-wrap items-center justify-between gap-2 px-6 ${side === 'right' ? 'mt-5 lg:mt-0' : ''}`}>
        <label htmlFor={id} className="font-display text-[19px] font-extrabold tracking-[-0.03em] text-foreground">
          {label}
        </label>
        <div className="flex items-center gap-3">
          {/*the bar runs from zero to the maximum, the dark mark is the minimum*/}
          <div aria-hidden="true" className="relative h-2 w-24 rounded-full bg-border sm:w-[150px]">
            <div
              className={`h-full rounded-full ${getMeterClass()}`}
              style={{ width: `${Math.min(length / MAX_CHAR_COUNT, 1) * 100}%` }}
            />
            <div
              className="absolute -bottom-1 -top-1 w-0.5 bg-foreground"
              style={{ left: `${(MIN_CHAR_COUNT / MAX_CHAR_COUNT) * 100}%` }}
            />
          </div>
          <span className={`text-sm font-medium tabular-nums ${getCharCountClass()}`}>
            {getCharCountMessage()}
          </span>
        </div>
      </div>
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        //a cancelled drag does not always fire dragleave, the next mouse move clears the indicator
        onMouseMove={() => setIsDragging(false)}
        className={`portfolio-field relative flex flex-col rounded-[20px] border border-border bg-card p-6 ${
          side === 'left' ? 'lg:rounded-r-none' : 'lg:rounded-l-none lg:border-l-0'
        }`}
      >
        {isDragging && !isLoading && (
          <div className="pointer-events-none absolute inset-2 z-10 flex items-center justify-center rounded-2xl border-2 border-dashed border-accent bg-muted opacity-90">
            <span className="font-display text-2xl font-bold tracking-[-0.03em] text-foreground">Drop the file to add its text</span>
          </div>
        )}
        <textarea
          id={id}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={placeholder}
          //no outline: the shadow of the field already shows which text area has the cursor
          className="h-64 w-full resize-none bg-transparent text-[15px] leading-relaxed text-foreground outline-none placeholder:text-subtle-foreground"
        />
        {/*the strip opens the file picker, a drop is taken by the whole field*/}
        <button
          type="button"
          onClick={() => fileInput.current?.click()}
          disabled={isLoading}
          //the visible words are the same in both fields, the label tells the two buttons apart
          aria-label={`${label}: drop a file here or choose one`}
          className="portfolio-control mt-4 flex h-[68px] w-full items-center justify-center gap-2.5 rounded-[14px] border-[1.5px] border-dashed border-subtle-foreground text-sm text-muted-foreground transition-colors hover:border-foreground disabled:opacity-30"
        >
          <Upload className="h-5 w-5 shrink-0" />
          {isLoading ? (
            <span>Loading...</span>
          ) : (
            <span>
              <span className="font-semibold text-foreground">Drop a file here</span> or{' '}
              <span className="underline underline-offset-4">choose one</span>
            </span>
          )}
        </button>
        <input
          ref={fileInput}
          type="file"
          accept=".txt,.docx,.pdf"
          onChange={handlePick}
          className="hidden"
        />
        {loadError != null && (
          <p role="alert" className="mt-3 text-xs text-destructive">{loadError}</p>
        )}
      </div>
    </>
  );
}