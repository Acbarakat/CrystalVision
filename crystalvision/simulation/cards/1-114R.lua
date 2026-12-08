return { activated = { cp_cost = { "Earth", "Earth" }, special_discard = true,
    on_resolve = function(ctx) local t = ctx:choose_forward(); if t then t:deal_damage(4000) end; ctx:source():gain_power(4000) end } }
