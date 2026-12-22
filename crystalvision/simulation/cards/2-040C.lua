-- Time Mage: 《Dull》: Choose 1 Forward. It loses Haste and First Strike until
-- the end of the turn.
local FORWARD = { kind = "Forward" }

return {
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then
                target:remove_keyword("Haste")
                target:remove_keyword("First Strike")
            end
        end,
    },
}
