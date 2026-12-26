-- Flan (7-081C): Put Flan into the Break Zone: Choose 1 Forward. If your
-- opponent doesn't pay 《3》, it cannot attack or block this turn.
-- Discard Flan: Choose 1 blocking Forward. It gains +1000 power until the end
-- of the turn. You can only use this ability if Flan is in your hand.
-- BLOCKED (not scripted): "Discard Flan: ... You can only use this ability if
-- Flan is in your hand." (needs activated abilities usable from the hand)
local FORWARD = { kind = "Forward" }
return {
    activated = {
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target and not ctx:may_pay({ "any", "any", "any" }, "opponent") then
                target:grant_keyword("Cannot Attack")
                target:grant_keyword("Cannot Block")
            end
        end,
    },
}
