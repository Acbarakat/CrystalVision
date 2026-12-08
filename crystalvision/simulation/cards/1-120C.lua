-- Monk: Earth + dull and sacrifice Monk; grant a Forward +2000 power.
return { activated = { cp_cost = { "Earth" }, dull_source = true, discard_source = true,
    on_resolve = function(ctx) local target = ctx:choose_forward(); if target then target:gain_power(2000) end end } }
