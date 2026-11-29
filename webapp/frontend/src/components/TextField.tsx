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

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    const file = event.dataTransfer.files[0];
    //a drop during loading would add its text to the old value and lose the loading file
    if (file && !isLoading) loadFile(file);
  };

  return (
    <div
      onDragOver={(event) => event.preventDefault()}
      onDrop={handleDrop}
      className="portfolio-field seam-cell flex flex-col p-6"
    >
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <label htmlFor={id} className="text-xs font-medium text-foreground">
          {label}
        </label>
        <div className="flex items-center gap-4">
          <span className={`text-xs tabular-nums ${getCharCountClass()}`}>
            {getCharCountMessage()}
          </span>
          <button
            type="button"
            onClick={() => fileInput.current?.click()}
            disabled={isLoading}
            className="text-xs font-medium text-foreground underline underline-offset-4 hover:text-muted-foreground disabled:opacity-30"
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