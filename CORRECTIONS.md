# Benchmark corrections

Changes to the images and reference transcriptions, by benchmark version. References come from volunteer transcriptions in the Library of Congress [By the People](https://crowd.loc.gov/) project; the original volunteer text is in the git history.

## 2.0 (December 2026)

### Images

| Image | Change | Reason |
|---|---|---|
| `mss425490178-6.jpg` | Removed | Byte-identical to a few-shot example in `samples/`, so every model saw its answer in the prompt. |
| `mss1288000540-5.jpg` | Added | Replacement for the removed page, drawn at random (seed 20261220) from the Blackwell Family Papers, chosen with weights proportional to each collection's share of Other typed/printed pages. First candidate that was a single typed or printed page of more than 25 words. Keeps the type counts at 160/120/80/40. |
| `2019713442-448.jpg` | Resized from 8224×2546 to 8000×2476 | Anthropic models reject images with a side longer than 8,000 pixels. |

### References

| Reference | Change |
|---|---|
| `mss3413201202-48.txt` | Added the printed letterhead and the "Postal note 85cts" margin note; corrected "13¢" to "75¢" and "Cardinally" to "Cordially"; marked the crossed-out "Mrs." as deleted, using the LoC bracket convention `[Mrs.]`. |
| `mss83434182-147.txt` | Completed rows 20–35, which had names only; corrected row 22 ("Brahm, Auigust" to "Becktol, J.") and row 14's company (C to G). |
| `2019713458-331.txt` | Moved the top-left handwritten note to the start to follow the page's reading order. Content unchanged. |
| `mss1288000540-5.txt` | New. Corrected the volunteer's "run" to "fun". |
| 21 files in the `mss83434…` series | Repaired double-encoded UTF-8 (for example `â€”` to `—`, `Â£` to `£`). |
| `mss83434137-26.txt` | Restored the ditto line `━` that the encoding damage had turned into `â”�`. |
| `mss1288002029-4.txt` | Replaced `¨` used as a quotation mark with `"`. |
