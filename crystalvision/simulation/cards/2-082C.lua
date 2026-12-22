-- Ranger (Backup): 《Earth》《Dull》: Choose 1 attacking Earth Forward. It gains
-- +1000 power until the end of the turn.
local TARGET = { kind = "Forward", attacking = true, element = "Earth" }
return {
    activated = {
        cp_cost = { "Earth" },
        dull_source = true,
        condition = function(ctx) return ctx:has_target(TARGET) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(TARGET)
            if target then target:gain_power(1000) end
        end,
    },
}
