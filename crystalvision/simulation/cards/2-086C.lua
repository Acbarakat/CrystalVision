-- Sorbet (Backup): 《Earth》《Earth》《Dull》: Choose 1 blocking Forward. For each
-- [Job (Moogle)] you control, it gains +1000 power until the end of the turn.
local TARGET = { kind = "Forward", blocking = true }
return {
    activated = {
        cp_cost = { "Earth", "Earth" },
        dull_source = true,
        condition = function(ctx) return ctx:has_target(TARGET) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(TARGET)
            if not target then return end
            local moogles = ctx:all_matching({
                kind = "Character", scope = "mine", job = "Moogle",
            })
            target:gain_power(1000 * #moogles)
        end,
    },
}
