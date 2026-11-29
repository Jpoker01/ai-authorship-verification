export function Footer() {
  return (
    <footer className="border-t border-border px-6 py-8 md:px-10 lg:px-16">
      <p className="mx-auto max-w-6xl text-center text-xs text-muted-foreground sm:text-left">
        © {new Date().getFullYear()} Jiří Pokorný
      </p>
    </footer>
  )
}
