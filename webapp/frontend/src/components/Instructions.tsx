import { Minus, Plus } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

interface Instruction {
  title: string;
  content: string;
}

interface InstructionsProperties {
  instructions: Instruction[];
  expandedInstructions: number[];
  onToggle: (index: number) => void;
}

export function Instructions({
    //receive an object of type InstructionProperties and pull the three fields out of it
  instructions,
  expandedInstructions,
  onToggle
}: InstructionsProperties) {
  return (
    <section id="instructions-section" className="mt-[var(--space-section-tight)] scroll-mt-16 py-[var(--space-section)]">
      <div className="mb-10 border-b border-border pb-5">
        <h2 className="font-display text-4xl font-black tracking-[-0.03em] text-foreground md:text-[46px]">About</h2>
      </div>
      <div className="border-t border-border">
        {instructions.map((instruction, index) => (
          <div key={index} className="border-b border-border">
            <button
              onClick={() => onToggle(index)}
              aria-expanded={expandedInstructions.includes(index)}
              className="portfolio-control group inline-flex w-full items-center justify-start gap-6 py-6 text-left"
            >
              <span className="flex-1 text-lg font-medium text-foreground transition-transform duration-300 group-hover:translate-x-1 md:text-xl">
                {instruction.title}
              </span>
              {expandedInstructions.includes(index) ? (
                <Minus className="h-4 w-4 shrink-0 text-muted-foreground" />
              ) : (
                <Plus className="h-4 w-4 shrink-0 text-muted-foreground" />
              )}
            </button>
            <AnimatePresence>
              {expandedInstructions.includes(index) && (
                <motion.div
                  initial={{ height: 0, opacity: 0 }}
                  animate={{ height: 'auto', opacity: 1 }}
                  exit={{ height: 0, opacity: 0 }}
                  transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
                  className="overflow-hidden"
                >
                  <p className="max-w-3xl whitespace-pre-wrap pb-8 leading-relaxed text-muted-foreground">
                    {instruction.content}
                  </p>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        ))}
      </div>
    </section>
  );
}
