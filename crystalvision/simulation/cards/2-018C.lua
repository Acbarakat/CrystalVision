-- Summoner (Fire): 《Dull》, put Summoner into the Break Zone: If a Forward
-- receives damage this turn, the damage increases by 1000 instead.
return {
    activated = {
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            ctx:add_turn_effect("damage_increase", { amount = 1000 })
        end,
    },
}
