-- Horne: 《Water》《Water》《Dull》: Draw 1 card for each [Job (Moogle)] you
-- control. Then, place as many cards as drawn from your hand at the bottom
-- of your deck in any order.
return {
    activated = {
        cp_cost = { "Water", "Water" },
        dull_source = true,
        on_resolve = function(ctx)
            local moogles = #ctx:all_matching({ kind = "Character", scope = "mine", job = "Moogle" })
            ctx:draw(moogles)
            ctx:hand_to_bottom(moogles)
        end,
    },
}
