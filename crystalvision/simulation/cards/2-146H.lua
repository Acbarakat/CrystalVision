-- Fusoya (Light Backup): 《Dull》: Choose 1 Forward. Deal it 7000 damage.
-- Fusoya deals you 1 point of damage.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(7000) end
            ctx:damage_controller(1)
        end,
    },
}
