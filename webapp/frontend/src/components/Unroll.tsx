import type { ReactNode } from 'react';

interface UnrollProperties {
  children: ReactNode;
}

//uncover the content from top to bottom, so the page below slides down instead of jumping
export function Unroll({ children }: UnrollProperties) {
  return (
    <div className="grid animate-unroll">
      {/*the row can only shrink to nothing when its content is allowed to be smaller than itself*/}
      <div className="min-h-0 overflow-hidden">{children}</div>
    </div>
  );
}
