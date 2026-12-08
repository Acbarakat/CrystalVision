return { on_enter = function(ctx) local t = ctx:choose_forward(); if t then t:gain_power(-5000) end end,
    on_ex_burst = function(ctx) local t = ctx:choose_forward(); if t then t:gain_power(-5000) end end,
    activated = { cp_cost = { "Lightning", "Lightning" }, dull_source = true, special_discard = true,
        on_resolve = function(ctx) local t = ctx:choose_forward(); if t then t:destroy() end; ctx:source():freeze() end } }
