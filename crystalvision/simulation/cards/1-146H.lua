-- Ricard: Lightning + put Ricard in Break Zone; a Forward cannot be broken this turn.
return { activated = { cp_cost = { "Lightning" }, discard_source = true,
    on_resolve = function(ctx) local target = ctx:choose_forward(); if target then target:prevent_break() end end } }
