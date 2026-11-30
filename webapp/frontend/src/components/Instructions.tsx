import { useRef, useState } from 'react';
import type { KeyboardEvent } from 'react';

interface InstructionItem {
  key: string;
  text: string;
}

//a tab holds a lead sentence, a text, a list of items, or any mix of them
export interface Instruction {
  title: string;
  lead?: string;
  text?: string;
  ordered?: boolean;
  items?: InstructionItem[];
}

interface InstructionListProperties {
  ordered: boolean;
  items: InstructionItem[];
}

//every item starts with its key in dark, the steps are numbered and the other lists have bullets
function InstructionList({ ordered, items }: InstructionListProperties) {
  const rows = items.map((item) => (
    <li key={item.key} className="pl-1">
      <b className="font-semibold text-foreground">{item.key}.</b> {item.text}
    </li>
  ));
  if (ordered) {
    return <ol className="list-decimal space-y-2 pl-[22px]">{rows}</ol>;
  }
  return <ul className="list-disc space-y-2 pl-[22px]">{rows}</ul>;
}

interface InstructionsProperties {
  instructions: Instruction[];
}

export function Instructions({ instructions }: InstructionsProperties) {
  //one text is shown at a time, the first one from the start
  const [activeIndex, setActiveIndex] = useState(0);
  const tabs = useRef<(HTMLButtonElement | null)[]>([]);

  //the arrow keys, Home and End move between the titles, Tab leaves the list
  function handleKeyDown(event: KeyboardEvent<HTMLButtonElement>) {
    const lastIndex = instructions.length - 1;
    let nextIndex = activeIndex;
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
      nextIndex = activeIndex === lastIndex ? 0 : activeIndex + 1;
    } else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
      nextIndex = activeIndex === 0 ? lastIndex : activeIndex - 1;
    } else if (event.key === 'Home') {
      nextIndex = 0;
    } else if (event.key === 'End') {
      nextIndex = lastIndex;
    } else {
      return;
    }
    event.preventDefault();
    setActiveIndex(nextIndex);
    tabs.current[nextIndex]?.focus();
  }

  return (
    <section id="instructions-section" className="mt-[var(--space-section-tight)] scroll-mt-16 py-[var(--space-section)]">
      <div className="mb-10 border-b border-border pb-5">
        <h2 className="font-display text-3xl font-black tracking-[-0.03em] text-foreground">About</h2>
      </div>
      {/*below the lg width the titles do not fit on one line, so there they stand one per row*/}
      <div role="tablist" aria-label="About" className="flex flex-col border-t border-border lg:flex-row lg:gap-x-9 lg:border-b lg:border-t-0">
        {instructions.map((instruction, index) => (
          <button
            key={index}
            role="tab"
            id={`instruction-tab-${index}`}
            aria-selected={index === activeIndex}
            aria-controls={`instruction-panel-${index}`}
            //only the open tab is in the Tab order, the arrow keys reach the others
            tabIndex={index === activeIndex ? 0 : -1}
            ref={(element) => {
              tabs.current[index] = element;
            }}
            onClick={() => setActiveIndex(index)}
            onKeyDown={handleKeyDown}
            //the negative margin puts the dark line of the open tab on top of the grey rule under it
            className={`portfolio-control border-b py-3.5 text-left text-lg font-medium transition-colors lg:-mb-px lg:border-b-2 lg:pb-3 lg:pt-0 ${
              index === activeIndex
                ? '-mb-px border-b-2 border-foreground text-foreground'
                : 'border-border text-muted-foreground hover:text-foreground lg:border-transparent'
            }`}
          >
            {instruction.title}
          </button>
        ))}
      </div>
      {/*all texts lie in one grid cell, so the section keeps the height of the longest and nothing jumps on a switch*/}
      <div className="grid pt-7">
        {instructions.map((instruction, index) => (
          <div
            key={index}
            role="tabpanel"
            id={`instruction-panel-${index}`}
            aria-labelledby={`instruction-tab-${index}`}
            className={`col-start-1 row-start-1 max-w-3xl leading-relaxed text-muted-foreground ${
              index === activeIndex ? '' : 'invisible'
            }`}
          >
            {instruction.lead != null && <p className="text-xl leading-normal text-foreground">{instruction.lead}</p>}
            {instruction.text != null && <p className="mt-3">{instruction.text}</p>}
            {instruction.items != null && <InstructionList ordered={instruction.ordered === true} items={instruction.items} />}
          </div>
        ))}
      </div>
    </section>
  );
}
