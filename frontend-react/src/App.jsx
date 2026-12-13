import { useEffect } from "react";
import { AppProvider, useApp } from "./context/AppContext";
import { useRoute } from "./lib/router";
import { ROUTE_META } from "./data/capabilities";
import AppShell from "./components/AppShell";
import { Link } from "./components/Link";
import { PageHeader } from "./components/ui";
import Overview, { OverviewEvidence } from "./pages/Overview";
import ImageInvestigation, { ImageInvestigationEvidence } from "./pages/ImageInvestigation";
import VideoInvestigation, { VideoInvestigationEvidence } from "./pages/VideoInvestigation";
import AudioInvestigation, { AudioInvestigationEvidence } from "./pages/AudioInvestigation";
import MultimodalPreview, { MultimodalEvidence } from "./pages/MultimodalPreview";
import EvidenceExplorer, { EvidenceExplorerEvidence } from "./pages/EvidenceExplorer";
import DatasetLab, { DatasetLabEvidence } from "./pages/DatasetLab";
import ResearchLab, { ResearchLabEvidence } from "./pages/ResearchLab";
import Reports, { ReportsEvidence } from "./pages/Reports";
import SystemAccess, { SystemEvidence } from "./pages/SystemAccess";

const ROUTES = {
  "/overview": { Page: Overview, Evidence: OverviewEvidence },
  "/investigate/image": { Page: ImageInvestigation, Evidence: ImageInvestigationEvidence },
  "/investigate/video": { Page: VideoInvestigation, Evidence: VideoInvestigationEvidence },
  "/investigate/audio": { Page: AudioInvestigation, Evidence: AudioInvestigationEvidence },
  "/multimodal": { Page: MultimodalPreview, Evidence: MultimodalEvidence },
  "/evidence": { Page: EvidenceExplorer, Evidence: EvidenceExplorerEvidence },
  "/datasets": { Page: DatasetLab, Evidence: DatasetLabEvidence },
  "/research": { Page: ResearchLab, Evidence: ResearchLabEvidence },
  "/reports": { Page: Reports, Evidence: ReportsEvidence },
  "/system": { Page: SystemAccess, Evidence: SystemEvidence },
};

function NotFound() {
  return (
    <>
      <PageHeader
        eyebrow="404"
        title="This workspace route does not exist"
        description="The requested screen is not part of this workstation. Nothing was executed and no evidence was produced."
        actions={<Link href="/overview" className="btn btn--primary">Return to overview</Link>}
      />
    </>
  );
}

function Routed() {
  const route = useRoute();
  const { analysis, videoAnalysis } = useApp();
  const entry = ROUTES[route];
  const Page = entry?.Page || NotFound;
  const Evidence = entry?.Evidence;
  const meta = ROUTE_META[route];

  useEffect(() => {
    const title = meta ? `${meta.title} · IndicDeepGuard` : "Not found · IndicDeepGuard";
    document.title = title;
    window.scrollTo({ top: 0, behavior: "auto" });
    const main = document.getElementById("main-content");
    if (main && document.activeElement && document.activeElement !== document.body) {
      main.focus({ preventScroll: true });
    }
  }, [route, meta]);

  return (
    <AppShell route={route} evidence={Evidence ? <Evidence /> : null}>
      <div className="route-view" key={route}>
        <Page />
      </div>
      <span className="sr-only" aria-live="polite">
        {analysis ? "An image analysis result is available." : ""}
        {videoAnalysis ? " A video analysis result is available." : ""}
      </span>
    </AppShell>
  );
}

export default function App() {
  return (
    <AppProvider>
      <Routed />
    </AppProvider>
  );
}
