-- Machinist (Backup): 《Earth》《Earth》《2》《Dull》, put Machinist into the
-- Break Zone: Choose 1 dull Forward of cost 4 or less. Break it.
local TARGET = { kind = "Forward", dull = true, max_cost = 4 }
return {
    activated = {
        cp_cost = { "Earth", "Earth", "any", "any" },
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(TARGET) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(TARGET)
            if target then target:destroy() end
        end,
    },
}
