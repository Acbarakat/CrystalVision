-- White Mage (4-061C): 《1》《ダル》, put White Mage into the Break Zone: Choose
-- 1 Forward. Activate it. It gains +1000 power until the end of the turn.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        cp_cost = { "any" },
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if not target then return end
            target:activate()
            target:gain_power(1000)
        end,
    },
}
