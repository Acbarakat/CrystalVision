# FFTCG markup icons

Source page: <https://ffdecks.com/card/search?data=%7B%22power%22:%7B%22comparison%22:%220%22%7D,%22orderBy%22:%7B%22order%22:%22serial%22,%22ascending%22:true%7D,%22hideReprints%22:false%7D>

Icons were retrieved on 2026-12-07 from FFDecks `.insert-row` markup. Original URLs are `https://ffdecks.com/assets/fftcg/markup/<Name>.png`. Included PNGs: `Fire`, `Ice`, `Wind`, `Earth`, `Lightning`, `Water`, `Light`, `Dark`, `Dull`, `Special`, `Crystal`. The Pygame cost renderer currently uses the eight element icons.

`render_card_cost_icons` uses printed `Card.cost` + `Card.elements`; it falls back to element letters if an icon cannot be loaded.

No separate third-party reuse license was independently verified; inclusion follows the repository owner's requested download. Verify reuse rights before distribution if required.
