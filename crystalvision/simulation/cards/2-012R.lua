-- Tellah (Backup): 《Dull》, put Tellah into the Break Zone: Choose 1 Forward.
-- Deal it 9000 damage.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(9000) end
        end,
    },
}
