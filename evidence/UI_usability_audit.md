# Usability audit of the website: what was changed and what was left

Audit: Floto (AI-based Chrome extension), 27 Dec 2026, nine screens (sign-in not included), 49 findings.
Scores before the changes, as reported by Floto: Dashboard 81, Video upload 80, Analysis result 84, Risk and alerts 84,
Reports 82, Activity log 81, Users 82, System settings 77, My profile 77. **The audit has not been repeated after the changes.**

Version before the changes: Git tag `ui-before-usability-audit` (branch `feature/ui-rework`). Changes: branch `feature/ui-usability-audit`.

## Changed

| Screen | Finding | Change |
|---|---|---|
| All nine | Many button styles | One button (same height, corners and font) in three kinds: filled, outlined, red. Text links in lists became outlined buttons |
| Dashboard | Many corner sizes | Four are left on the screens after sign-in: large card, button, small box, round |
| Dashboard | 11 px text; clipped names | At least 12 px; long names shortened in the middle, full name on hover |
| Dashboard, Users | Small menu button | Click area 40 x 40 px, stronger border |
| Dashboard | Delete icon on pictures | Always visible, round, 40 px, dark background with border |
| Dashboard | Thin level bar | Taller, with the number of videos on it |
| Video upload | Delete looks active with nothing selected | It was already disabled; now it also looks grey |
| Video upload | "Open" far from the name; missing badges | Row highlight and real button; "Not analysed", "Analysing" or "No result" badge |
| Analysis, Risk | Many text colours | Shades merged |
| Analysis | Small area labels; card that is a button; hidden Edit; speed control | Larger labels; only the button is clickable; Edit in the card header; speed has an icon |
| Risk | Response far from the alert; abstract area names | Response next to the alert; faint video frame behind the areas |
| Reports | Hour labels; Set date and Open; clipped and long names; profile row | Centred; buttons; shortened in the middle; same height as the menu rows |
| Activity log, My profile | Clipped details | The full text wraps |
| Users | "Manage" small and far away | 40 px button, row highlight; unclear column "Actions" renamed "Logged actions" |
| Settings | Two ways of saving | Both cards have Save changes, Restore defaults and a "not saved yet" note |
| Settings | Values far from labels; small scale labels; menu cut off in a low window | Value beside the label; larger labels; the menu becomes compact in a low window |
| My profile | Save button position; two picture buttons; password field widths | Bottom left; camera button only; three equal fields |

## Left as it was

| Screen | Finding | Reason |
|---|---|---|
| Risk | Level shown in different styles | Not correct: "Time at each level" already uses the same badges as the cards |
| Risk | Top bar feels cramped | The bar was made lower on purpose, at the project leader's request |
| Activity log | "Clear" is red | It deletes entries for good, which is what red is for. Renamed "Clear log" to say so |
| Activity log | Profile area has a heavier background than the active page | Not correct: it has no background unless My profile is open |
| Activity log | Gap beside "Last sign-ins" | It is the same 24 px gap as between all cards |

Checked in the browser on the SQLite test database, in light and dark: every screen in light, Dashboard and Risk and alerts in dark.
