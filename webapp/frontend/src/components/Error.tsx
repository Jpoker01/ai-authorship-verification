import {CircleX} from 'lucide-react';

interface ErrorSectionProperties {
  error: string;
}

export function Error({ error }: ErrorSectionProperties) {
  return (
    <div role="alert" className="animate-fade-up mt-10 flex items-start gap-4 border-l-2 border-destructive bg-destructive-soft p-6">
      <CircleX className="mt-0.5 h-5 w-5 shrink-0 text-destructive" />
      <div>
        <p className="text-[11px] font-medium text-muted-foreground">Error</p>
        <p className="mt-2 text-foreground">{error}</p>
      </div>
    </div>
  )
}
