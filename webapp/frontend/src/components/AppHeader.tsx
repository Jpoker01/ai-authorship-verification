import { useEffect, useState } from 'react';
import { ArrowDown, ArrowUpRight } from 'lucide-react';

export function AppHeader() {
  const [isScrolled, setIsScrolled] = useState(() => window.scrollY > 30);

  //the navigation bar is transparent only at the very top of the page
  useEffect(() => {
    const handleScroll = () => setIsScrolled(window.scrollY > 30);
    window.addEventListener('scroll', handleScroll, { passive: true });
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  const scrollToSection = (sectionId: string) => {
    const section = document.getElementById(sectionId);
    if (section) {
      section.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  return (
    <>
      <nav className={`fixed inset-x-0 top-0 z-50 transition-all duration-500 ${isScrolled ? 'nav-scrolled' : ''}`}>
        <div className="flex h-16 items-center justify-between px-6 md:px-10 lg:px-16">
          <button
            onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
            aria-label="Back to top"
            className="portfolio-control portfolio-wipe portfolio-mark inline-flex items-center justify-center"
          >
            <span className="portfolio-wipe-label">AV</span>
          </button>
          <div className="flex items-center gap-2 md:gap-3">
            <button
              onClick={() => scrollToSection('verification-section')}
              className="portfolio-control portfolio-wipe portfolio-nav-link inline-flex items-center justify-center font-nav text-[18px] font-medium uppercase tracking-[0.14em]"
            >
              <span className="portfolio-wipe-label">Verify</span>
            </button>
            <button
              onClick={() => scrollToSection('instructions-section')}
              className="portfolio-control portfolio-wipe portfolio-nav-link inline-flex items-center justify-center font-nav text-[18px] font-medium uppercase tracking-[0.14em]"
            >
              <span className="portfolio-wipe-label">About</span>
            </button>
            <a
              href="https://github.com/Jpoker01/ai-authorship-verification"
              target="_blank"
              rel="noopener noreferrer"
              className="portfolio-control portfolio-wipe portfolio-nav-link hidden items-center justify-center gap-1 font-nav text-[18px] font-medium uppercase tracking-[0.14em] sm:inline-flex"
            >
              <span className="portfolio-wipe-label">GitHub</span>
              <ArrowUpRight className="h-4 w-4" />
            </a>
          </div>
        </div>
      </nav>

      <header className="flex min-h-[78svh] flex-col justify-center px-6 py-[var(--space-section)] md:px-10 lg:px-16">
        <div className="mx-auto w-full max-w-6xl">
          <p className="animate-fade-up text-xl font-medium text-foreground md:text-2xl">
            Diploma thesis project
          </p>
          <h1 className="animate-fade-up mt-6 text-5xl/[1.02] font-extrabold tracking-tight text-foreground [animation-delay:100ms] sm:text-7xl/[1.02] lg:text-8xl/[1.02]">
            Authorship
            <br />
            <span className="font-light text-muted-foreground">Verification</span>
          </h1>
          <p className="animate-fade-up mt-8 max-w-xl text-lg leading-relaxed text-muted-foreground [animation-delay:200ms]">
            Estimating the likelihood that two texts were written by the same individual, using
            selected artificial intelligence methods.
          </p>
          <div className="animate-fade-up mt-10 flex flex-wrap items-center gap-8 [animation-delay:300ms]">
            <button
              onClick={() => scrollToSection('verification-section')}
              className="portfolio-control portfolio-action group inline-flex items-center justify-center gap-2 text-foreground transition-colors hover:text-muted-foreground"
            >
              Try it
              <ArrowDown className="h-4 w-4 transition-transform group-hover:translate-y-0.5" />
            </button>
            <button
              onClick={() => scrollToSection('instructions-section')}
              className="portfolio-control portfolio-action inline-flex items-center justify-center text-foreground underline-offset-8 transition-colors hover:text-muted-foreground hover:underline"
            >
              Learn more
            </button>
          </div>
        </div>
      </header>
    </>
  );
}
