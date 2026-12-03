# Presenting with notes on a second screen

`./present.sh [deck]` starts the server and opens the deck. Without an argument it opens lecture 7.

## The two screens

1. Put the deck window on the projector and press `F`. The slides are fullscreen over there.
2. Press `S`. A second window opens with the speaker notes for the current slide, a clock, a timer,
   and the next slide. Drag it to the laptop screen and maximise it.
3. Drive the talk from the notes window: the arrow keys move both windows, so the projector always
   shows what the notes window is on. Clicking a slide in the notes window's preview jumps both there.

If `S` does nothing, the browser blocked the popup. Allow popups for `localhost:8765` and press `S` again.
Firefox and Chrome both do this; Safari is fussier about popups.

## The other keys

| key | what it does |
|---|---|
| `F` | fullscreen |
| `S` | speaker notes window |
| `O` | overview grid of every slide |
| `?` | list every shortcut |
| `B` / `.` | black out the projector |
| arrows, space | next and previous |

## Notes live in the deck

Every slide's notes are the `Note:` line at the end of that slide in `lectures/*.md`. They carry the
sources, the numbers' provenance, what to say, and which parts are taken on trust. Editing the deck
edits what the notes window shows; reload both windows after a change.

Two slides carry no notes: the title slide and the next-week slide. Everything else has one.

## Printing

`?print-pdf` in the URL gives a handout: `http://localhost:8765/?deck=lectures/07-data-mixing.md?print-pdf`,
then print to PDF from the browser. Set margins to none and "background graphics" on.
