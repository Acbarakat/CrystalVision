return { activated = { cp_cost = { "Lightning" }, special_discard = true,
    on_resolve = function(ctx) ctx:source():activate(); ctx:source():grant_keyword("First Strike") end } }
