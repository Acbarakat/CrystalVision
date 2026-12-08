-- Monk: Earth + dull + put Monk into the Break Zone; choose 1 Forward.
-- It gains +2000 power until the end of the turn.
return {
    activated = {
        cp_cost = { "Earth" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_forward()
            if target then target:gain_power(2000) end
        end,
    },
}
