-- Cannoneer (3-021C): 《火》《火》《火》《ダル》, put Cannoneer into the Break
-- Zone: Choose 2 Forwards. Deal them 5000 damage.
return {
    activated = {
        cp_cost = { "Fire", "Fire", "Fire" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            for _, target in ipairs(ctx:choose_targets({ kind = "Forward", count = 2 })) do
                target:deal_damage(5000)
            end
        end,
    },
}
