-- Red XIII: entry power boost; Cosmo Memory damages all opposing Forwards.
return { on_enter = function(ctx) local t = ctx:choose_forward(); if t then t:gain_power(3000) end end,
    activated = { cp_cost = { "Fire", "Fire", "Fire", "Fire" }, dull_source = true,
        special_discard = true, on_resolve = function(ctx) ctx:deal_damage_opponent_forwards(6000) end } }
