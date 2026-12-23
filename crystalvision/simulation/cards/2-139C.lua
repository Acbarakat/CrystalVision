-- Larsa: If a Forward you control is dealt damage less than its power, the
-- damage becomes 0 instead. 《Water》《Dull》: Choose 1 blocking Forward. It
-- gains +2000 power until the end of the turn.
local TARGET = { kind = "Forward", blocking = true }
return {
    prevent_damage_below_power = true,
    activated = {
        cp_cost = { "Water" },
        dull_source = true,
        condition = function(ctx) return ctx:has_target(TARGET) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(TARGET)
            if target then target:gain_power(2000) end
        end,
    },
}
