export function Footer() {
  return (
    <footer className="border-t border-border px-6 py-8 md:px-10 lg:px-16">
      <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-3 text-[11px] text-muted-foreground sm:flex-row">
        <span>© {new Date().getFullYear()} Jiří Pokorný</span>
        <div className="flex items-center gap-6">
          <a
            href="https://theses.cz/id/e4dx2c/"
            target="_blank"
            rel="noopener noreferrer"
            className="hover:text-foreground"
          >
            Thesis
          </a>
          <a
            href="https://github.com/Jpoker01/ai-authorship-verification"
            target="_blank"
            rel="noopener noreferrer"
            className="hover:text-foreground"
          >
            GitHub
          </a>
        </div>
      </div>
    </footer>
  )
}
