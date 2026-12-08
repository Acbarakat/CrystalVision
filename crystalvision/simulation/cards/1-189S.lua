return { activated = { cp_cost = { "Fire" }, special_discard = true,
    on_resolve = function(ctx) local t = ctx:choose_forward(); if t then t:dull(); t:deal_damage(6000) end end } }
