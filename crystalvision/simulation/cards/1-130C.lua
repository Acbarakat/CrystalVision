return { activated = { cp_cost = { "Lightning", "Lightning" }, dull_source = true, discard_source = true,
    on_resolve = function(ctx) local t = ctx:choose_forward_filtered("all", nil, "damaged"); if t then t:destroy() end end } }
