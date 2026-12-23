-- Summoner (3-081C): 《土》《土》《ダル》, put Summoner into the Break Zone:
-- Cast 1 Summon of cost 6 or less from your hand without paying the cost.
return {
    activated = {
        cp_cost = { "Earth", "Earth" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            ctx:cast_summon_from_hand({ max_cost = 6 })
        end,
    },
}
