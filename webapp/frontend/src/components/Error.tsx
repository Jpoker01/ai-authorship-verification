interface ErrorSectionProperties {
  error: string;
}

//shown in the place of the result card, in its shape, when a comparison did not produce a result
export function Error({ error }: ErrorSectionProperties) {
  return (
    <div
      role="alert"
      className="animate-fade-up mt-10 rounded-[20px] border border-[color-mix(in_oklch,var(--destructive)_18%,transparent)] bg-destructive-soft p-8"
    >
      <div className="flex items-center justify-between gap-4">
        <div>
          <p className="text-[13px] font-medium text-muted-foreground">Result</p>
          <p className="mt-2 font-display text-3xl font-extrabold tracking-[-0.03em] text-foreground">No result</p>
        </div>
        <span className="flex h-12 w-12 shrink-0 items-center justify-center rounded-full bg-destructive text-white">
          {/*an exclamation mark: a stroke and a dot under it*/}
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" aria-hidden="true" className="h-7 w-7">
            <path d="M12 6v8M12 18v.2" />
          </svg>
        </span>
      </div>
      <p className="mt-5 text-[15px] leading-relaxed text-muted-foreground">{error}</p>
    </div>
  )
}
