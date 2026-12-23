-- Agrias: Judgment Blade 《S》《Dull》: Choose 1 Forward of cost 3 or less
-- opponent controls. Break it.
local TARGET = { kind = "Forward", scope = "opponent", max_cost = 3 }
return {
    activated = {
        dull_source = true,
        special_discard = true,
        condition = function(ctx) return ctx:has_target(TARGET) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(TARGET)
            if target then target:destroy() end
        end,
    },
}
