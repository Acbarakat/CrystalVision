-- Goblin (4-081C): Put Goblin into the Break Zone: Choose 1 Forward. It gains
-- +2000 power until the end of the turn.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:gain_power(2000) end
        end,
    },
}
