import { useRef, useState } from 'react';
import { MIN_CHAR_COUNT, MAX_CHAR_COUNT } from '../services/config';
import { FileLoadError, readTextFile } from '../services/fileText';

interface TextFieldProperties {
  id: string;
  label: string;
  placeholder: string;
  value: string;
  onChange: (text: string) => void;
}

//one text area that takes pasted text, a picked file or a dropped file
export function TextField({ id, label, placeholder, value, onChange }: TextFieldProperties) {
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

  return (
    <div
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      //a cancelled drag does not always fire dragleave, the next mouse move clears the indicator
      onMouseMove={() => setIsDragging(false)}
      className="portfolio-field seam-cell relative flex flex-col p-6"
    >
      {isDragging && !isLoading && (
        <div className="pointer-events-none absolute inset-2 z-10 flex items-center justify-center rounded-2xl border-2 border-dashed border-accent bg-muted opacity-90">
          <span className="font-display text-2xl font-bold tracking-[-0.03em] text-foreground">Drop the file to add its text</span>
        </div>
      )}
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <label htmlFor={id} className="text-sm font-semibold text-foreground">
          {label}
        </label>
        <div className="flex items-center gap-4">
          <span className={`text-sm tabular-nums ${getCharCountClass()}`}>
            {getCharCountMessage()}
          </span>
          <button
            type="button"
            onClick={() => fileInput.current?.click()}
            disabled={isLoading}
            className="text-sm font-semibold text-foreground underline underline-offset-4 hover:text-muted-foreground disabled:opacity-30"
          >
            {isLoading ? 'Loading...' : 'Load file'}
          </button>
          <input
            ref={fileInput}
            type="file"
            accept=".txt,.docx,.pdf"
            onChange={handlePick}
            className="hidden"
          />
        </div>
      </div>
      <textarea
        id={id}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className="h-80 w-full resize-none bg-transparent text-[15px] leading-relaxed text-foreground placeholder:text-subtle-foreground"
      />
      {loadError != null && (
        <p role="alert" className="mt-3 text-xs text-destructive">{loadError}</p>
      )}
    </div>
  );
}