return { keywords = { "Brave" },
    activated = { cp_cost = { "any" }, dull_source = true, special_discard = true,
        on_resolve = function(ctx) ctx:deal_damage_opponent_forwards(4000) end },
    activated2 = { cp_cost = { "any", "any", "any" }, dull_source = true,
        special_discard = true, on_resolve = function(ctx)
            local target = ctx:choose_forward(); if target then target:destroy() end
        end } }
