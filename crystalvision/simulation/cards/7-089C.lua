-- Coeurl (7-089C): Put Coeurl into the Break Zone: Choose 1 Forward. Until the
-- end of the turn, it gains +3000 power, Haste, First Strike and Brave.
-- Discard Coeurl: Choose 1 Monster of cost 1. Break it. You can only use this
-- ability if Coeurl is in your hand.
-- BLOCKED (not scripted): "Discard Coeurl: ... You can only use this ability if
-- Coeurl is in your hand." (needs activated abilities usable from the hand)
local FORWARD = { kind = "Forward" }
return {
    activated = {
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if not target then return end
            target:gain_power(3000)
            target:grant_keyword("Haste")
            target:grant_keyword("First Strike")
            target:grant_keyword("Brave")
        end,
    },
}
