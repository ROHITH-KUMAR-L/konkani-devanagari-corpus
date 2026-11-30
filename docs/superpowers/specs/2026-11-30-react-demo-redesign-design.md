# React demo redesign

## Intent
Make the local Konkani NLP demo feel like a useful research publication rather than a generic generated product site. Lead with the corpus story and give visitors a direct path into the actual tools.

## Goals and constraints
- Preserve all eight working demos and the existing `/api/*` contracts.
- Replace phase-based navigation and descriptions with subject-based language throughout the website.
- Rebuild the website in React JSX, bundled locally; the Python server continues to serve the app and API without a second runtime server.
- Use restrained editorial typography, warm neutral surfaces, dark readable ink, a muted accent, firm borders, minimal radius, no shadows/gradients/decorative icons/emoji/motion, and responsive navigation.
- In language-check results show **Konkani** or **Non-Konkani**, retaining the backend's explanatory diagnostics. Do not represent a UI relabel as a classifier fix.
- Keep the source and model provenance, limitations, and locally running status accurate. No invented testimonials or product claims.

## Approaches
Browser-loaded JSX/CDN is simpler but conflicts with local/offline use. A bundled React app served by the existing Python server adds a build step but preserves the local experience and existing API. Use the bundled app.

## Non-goals
Changing the language classifier or training models is not in this first frontend pass. In particular, the Latin-suffix misclassification in the supplied screenshot remains a backend issue to address with a separate regression test.
