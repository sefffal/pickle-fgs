# fields/

| File | Contents |
|---|---|
| `registry.json` | Every FGS1r field: its targets, data, reference stars, or why it is left out (`scripts/fields.py`) |
| `targets.json` | The hand-written part: names, coordinates, known companions |
| `exposures.csv.gz` | Observing mode, FGS unit and filter of each exposure |
| `decisions/<star>.json` | What was found when the reduction of that star was checked, and any setting changed for it |

## How each star was checked

Every star is first reduced with the same recipe and no special settings. Then someone goes through
`python scripts/field_report.py <star>`, which leaves out the comparison of the target with Gaia:

1. **Is it the right star?** The commanded position (with proper motion), the brightness, and for a
   resolved pair which component FGS locked on.
2. **Are the references the stars we think they are?** Counts against Gaia magnitude agree to about
   0.05 mag for a correct match.
3. **Could an unused reference be recovered?** For instance a star whose catalogued position in the
   observing plan was wrong.
4. **Does each reference sit at its Gaia place?** Each is solved as if it were the target.
5. **Does the result rest on one star?** Each reference is left out in turn.
6. **Do the mis-locks look like mis-locks?** Real ones are 45–90 mas along one axis. Larger jumps mean
   lost guiding or the other star of a pair.
7. **Does the star itself move?** For a binary, motion within a season must not be counted as jitter.

**A setting is changed only for a reason that has nothing to do with whether the target agrees with
Gaia.** The reason is written down before the comparison is looked at
(`python scripts/field_report.py <star> --compare`). Anything changed afterwards is recorded separately,
under `after_comparison`, with its independent evidence.

All stars were reduced again after the last check, with the final calibration and error model (spec/04 §2.1, spec/06 §5). The summaries and caveats
were brought up to date. Numbers in `checks` and `comparison` are those of the check; the files differ from them, mostly by a fraction of an
error bar. Numbers that needed the orbit of a binary (GJ 54, GJ 1245, LHS 224) are from the check, too.

## decisions/<star>.json

```json
{
 "slug": "ru_peg",
 "grade": "A",
 "summary": "One or two sentences for someone about to fit this file.",
 "caveats": ["Things a user must know, one per line."],
 "settings": {"why": "Evidence for each setting below."},
 "checks": "What was looked at and found, briefly.",
 "comparison": "How the result compares with Gaia DR4 and published values.",
 "after_comparison": ""
}
```

| Grade | Meaning |
|---|---|
| A | Nothing wrong was found; use the errors as they are |
| B | Usable, with the caveats listed |
| C | Limited: few epochs, few references, or an absolute position that rests on one star |
| X | Not released; the summary says why |

`settings` may hold (all optional): `drop_refs` (Gaia source ids), `star_priors`
(`{"source_id": width_mas}`, a reference whose position is not trusted but which still measures the
plate; or four numbers, mean RA*, mean Dec and their widths, for a known offset from Gaia), `admit_refs`
(`{"source_id": width_mas}`, a star that fails the rules for references but is used with such a position), `drop_exposures` (rootname prefixes, e.g. `"fbg250"` for a whole orbit), `target_jitter_mas`,
`max_bad`, `max_offset_arcsec`.
