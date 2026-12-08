return { on_block = function(ctx) ctx:source():gain_power(4000) end,
    activated = { cp_cost = { "Earth" }, on_resolve = function(ctx) ctx:source():grant_keyword("Brave") end },
    activated2 = { cp_cost = { "Earth" }, special_discard = true,
        on_resolve = function(ctx) local s = ctx:source(); s:gain_power(s:power()) end } }
