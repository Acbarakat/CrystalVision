return {
    activated = { dull_source = true, sacrifice_backup = true,
        on_resolve = function(ctx) local t = ctx:choose_forward(); if t then t:deal_damage(5000) end end },
    activated2 = { cp_cost = { "Lightning" }, dull_source = true, special_discard = true,
        on_resolve = function(ctx) local t = ctx:choose_forward(); if t then t:deal_damage(10000) end end }
}
