-- Moogle (THEATRHYTHM) (4-139C): 《水》《ダル》, put Moogle (THEATRHYTHM) into the
-- Break Zone: Draw 1 card.
return {
    activated = {
        cp_cost = { "Water" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx) ctx:draw(1) end,
    },
}
