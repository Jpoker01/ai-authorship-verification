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
            className="portfolio-control portfolio-mark inline-flex items-center justify-center"
          >
            {/*the letters of the favicon, drawn inline so they have no background*/}
            <svg viewBox="6 6 52 52" fill="currentColor" aria-hidden="true" className="h-full w-full">
              <path d="M22.3 19.7Q23.6 19.7 25.4 19.9Q27.1 20.2 29.1 20.7Q28.8 22.4 28.5 25Q28.1 27.5 27.7 30.2Q27.4 32.9 27.1 35.1Q26.9 37.3 26.9 38.6Q26.9 39.4 27.1 39.7Q27.3 39.9 27.6 39.9Q28.1 39.9 28.7 39.1Q29.4 38.3 30 36.2L32.5 37Q32.3 38 31.9 39.2Q31.4 40.5 30.6 41.7Q29.8 42.8 28.7 43.6Q27.5 44.3 25.9 44.3Q24.4 44.3 23.3 43.4Q22.2 42.5 22.2 40Q22.2 39.4 22.2 38.7Q22.3 37.9 22.4 37.3H22.3Q21.5 39.3 20.5 40.7Q19.5 42.1 18.5 42.9Q17.5 43.7 16.4 44Q15.4 44.3 14.3 44.3Q11.7 44.3 9.8 42.2Q8 40.1 8 35.7Q8 32.5 8.9 29.6Q9.9 26.7 11.7 24.5Q13.6 22.2 16.2 20.9Q18.9 19.7 22.3 19.7ZM20.5 22.8Q19.2 22.8 18.1 23.6Q17 24.5 16.1 26.1Q15.3 27.8 14.9 30.2Q14.5 32.7 14.5 36Q14.5 37.9 14.9 39Q15.4 40.1 16.3 40.1Q17.3 40.1 18.2 39.1Q19.1 38 19.8 36.2Q20.6 34.4 21.1 32.1Q21.6 29.9 22 27.5Q22.4 25.2 22.5 23.1Q22.2 23 21.6 22.9Q21 22.8 20.5 22.8Z" />
              <path d="M49.8 19.7Q51.3 19.7 52.5 20.4Q53.6 21 54.4 22.2Q55.2 23.4 55.6 25Q56 26.5 56 28.3Q56 30.7 55.1 33.5Q54.3 36.3 52.7 38.8Q51 41.2 48.7 42.8Q46.4 44.3 43.4 44.3Q41.3 44.3 39.9 43.4Q38.6 42.5 38 40.9Q37.4 39.2 37.4 37Q37.4 35.7 37.5 34.1Q37.6 32.5 37.8 30.8Q37.9 29.1 38 27.6Q38.1 26.1 38.1 25.3Q38.1 24.5 37.9 24.3Q37.6 24.1 37.4 24.1Q36.9 24.1 36.3 24.9Q35.7 25.7 35.1 27.8L32.6 27Q32.8 26.1 33.3 24.8Q33.8 23.5 34.7 22.3Q35.6 21.2 36.9 20.4Q38.1 19.7 39.7 19.7Q41.5 19.7 42.5 20.4Q43.5 21.2 43.9 22.4Q44.2 23.6 44.2 25.1Q44.2 26.7 44.1 28.5Q44 30.2 43.8 32.1Q43.6 33.9 43.5 35.5Q43.4 37 43.4 38.1Q43.4 38.6 43.5 39.2Q43.6 39.8 44 40.3Q44.3 40.8 45.1 40.8Q46.4 40.7 47.7 39.8Q49 38.9 50.1 37.2Q51.2 35.5 51.8 33.4Q52.5 31.1 52.5 28.7Q52.5 28.2 52.4 27.6Q52.3 27.1 52.1 26.6Q52 26.1 51.8 25.7Q51.6 25.3 51.3 25.1Q50.9 25.4 50.4 25.6Q49.8 25.9 49.1 25.9Q48.2 25.9 47.2 25.2Q46.2 24.5 46.2 23Q46.2 22.3 46.5 21.5Q46.9 20.8 47.7 20.2Q48.5 19.7 49.8 19.7Z" />
            </svg>
          </button>
          <div className="flex items-center gap-2 md:gap-3">
            <button
              onClick={() => scrollToSection('verification-section')}
              className="portfolio-control portfolio-wipe portfolio-nav-link inline-flex items-center justify-center text-[15px] font-semibold"
            >
              <span className="portfolio-wipe-label">Verify</span>
            </button>
            <button
              onClick={() => scrollToSection('instructions-section')}
              className="portfolio-control portfolio-wipe portfolio-nav-link inline-flex items-center justify-center text-[15px] font-semibold"
            >
              <span className="portfolio-wipe-label">About</span>
            </button>
            <a
              href="https://github.com/Jpoker01/ai-authorship-verification"
              target="_blank"
              rel="noopener noreferrer"
              className="portfolio-control portfolio-wipe portfolio-nav-link hidden items-center justify-center gap-1 text-[15px] font-semibold sm:inline-flex"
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
          <h1 className="animate-fade-up mt-6 font-display text-5xl/[0.98] font-extrabold tracking-[-0.04em] text-foreground [animation-delay:100ms] sm:text-7xl/[0.98] lg:text-[108px]/[0.98]">
            Authorship
            <br />
            <span className="font-light">Verification</span>
          </h1>
          <p className="animate-fade-up mt-8 max-w-xl text-lg leading-relaxed text-muted-foreground [animation-delay:200ms]">
            Estimating the likelihood that two texts were written by the same individual, using
            selected artificial intelligence methods.
          </p>
          <div className="animate-fade-up mt-10 flex flex-wrap items-center gap-8 [animation-delay:300ms]">
            <button
              onClick={() => scrollToSection('verification-section')}
              className="portfolio-control portfolio-action portfolio-primary group inline-flex items-center justify-center gap-2"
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
