-- Yuffie (Wind, 1-085R): Yuffie cannot be blocked by a Forward of cost 4 or
-- more (printed text, enforced by Game._is_block_legal).
-- Bloodfest 《S》《ダル》: Choose up to 3 Forwards. Divide 6000 damage among
-- them as you like. (Unit must be 1000.)
return {
    activated = {
        special_discard = true,
        dull_source = true,
        on_resolve = function(ctx)
            local targets = ctx:choose_targets({
                kind = "Forward", count = 3, up_to = true,
            })
            ctx:divide_damage(targets, 6000, 1000)
        end,
    },
}
