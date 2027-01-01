import { PatternReport } from './PatternReport';
import { Page, PrintButton } from './common';

/** Many recordings together: which hours need attention. One recording is on Analysis result and Risk and alerts. */
export function ReportsScreen({ review }: { review: (id: string) => void }) {
  return <Page title="Reports" subtitle="When the crowd needs attention, over many recordings" action={<PrintButton />}><PatternReport review={review} /></Page>;
}
