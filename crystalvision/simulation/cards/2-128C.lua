-- Summoner (Water): 《Dull》: Cast 1 Summon of cost 2 or less from your hand
-- without paying the cost.
return {
    activated = {
        dull_source = true,
        on_resolve = function(ctx)
            ctx:play_summon_from_hand(2)
        end,
    },
}
