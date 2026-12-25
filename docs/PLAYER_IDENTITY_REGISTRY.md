# Season-scoped player identity registry

The football intelligence store can retain human-verified links from a
provider's exact player ID to an official FPL player ID. The identity key is
`provider + season + source_player_id`; names and clubs are retained as review
context and are never identity keys.

## FPL season catalogues

Mapping approval requires an explicitly attested catalogue for the exact
season. Catalogues are user-provided CSV files with these columns:

```csv
fpl_player_id,player_name,club,position
```

`position` is optional. IDs must be positive whole numbers and unique within
the file. The reviewer supplies an HTTPS source URL, source description,
verification evidence, and reviewer name, then confirms that the source may be
stored for this use and that the IDs belong to the selected season. This
workflow does not fetch FPL data or ship historical catalogue records. A
missing or ambiguous catalogue blocks mapping approval.

Catalogue and mapping records are immutable content-addressed JSON under the
configured Co-Pilot store. The default is `.local/football-intelligence`,
which is ignored by Git. A later catalogue revision for the same season is a
new record; the latest unambiguous verified revision is used.

## Suggestions and approval

Candidate suggestions compare reference name, club, and position fields for
review display only. They do not save mappings or enrich observations. The
reviewer must explicitly select a catalogue FPL ID, provide evidence, and
confirm the season-specific identity. The reviewer label is self-reported by
the current single-manager UI; it is not an authenticated account identity.

## Source-linked Co-Pilot observations

The Co-Pilot can store a manager-written summary with a publisher name, HTTPS
source URL, and optional ISO 8601 publication time. These records are marked
`SOURCE_LINKED_UNVERIFIED`; the app does not fetch or copy article text, infer a
player identity, or treat the report as verified. A reviewer can open the
original link and record a separate assessment. These notes do not alter FPL
forecasts, lineups, transfers, captaincy, or player mappings.

Human source reviews are separate append-only records with one of three
statuses: `SUPPORTS_SUMMARY`, `CONTRADICTS_SUMMARY`, or `UNCERTAIN`. Each review
requires a reviewer and a description of what was checked. A review does not
rewrite the original note or promote it to verified provider evidence.

## Ingestion boundary

Every adapter emits the shared player-match observation contract. Ingestion
looks up the exact provider, season, and source player ID in the verified
registry. Only a mapping that also exists in the exact-season FPL catalogue is
attached. Unregistered adapter-supplied IDs are cleared to unknown. Unmapped
observations remain stored with `fpl_player_id: null` and a warning.

Provider adapters pass a common `MatchBundle` and `RawDocument` through
`fpl_intelligence.sources.base`; shared ingestion and storage do not depend on
the StatsBomb implementation. A new provider still needs its own permitted
fetcher and normalizer, and must preserve source timestamps and exact raw
response bytes for the existing provenance checks.

The registry does not change FPL forecasts, transfers, lineups, or captaincy.
OpenPlay and Open Matchday adapters are not included; their data permission and
provenance review remains a separate prerequisite.

## Saved prediction outcome links

A structured Co-Pilot claim may optionally name an exact FPL Gameweek and model
version. The dashboard can then display a read-only match from the existing
forecast log using exact season, Gameweek, FPL player ID, and model-version
keys. It requires one unique snapshot created by the saved deadline. Missing,
duplicate, or post-deadline snapshots are not treated as evidence. A blank
actual remains pending; zero points is a recorded outcome. This view does not
write to the forecast log or affect recommendations.
