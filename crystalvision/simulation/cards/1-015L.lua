-- Jecht: For each Forward opponent controls, Jecht gains +1000 power. /
-- Ultimate Jecht Shot 《S》《Fire》《2》《Dull》: Choose 1 Forward. Break it.
return {
    power_grants = { { amount = 1000, scale = "opponent_forwards" } },
    activated = {
        cp_cost = { "Fire", "any", "any" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_forward()
            if target then target:destroy() end
        end,
    },
}
