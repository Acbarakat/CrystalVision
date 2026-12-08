return { activated = { cp_cost = { "any", "any" }, dull_source = true, special_discard = true,
    on_resolve = function(ctx) local t = ctx:choose_backup(); if t then t:destroy() end end } }
