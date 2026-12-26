-- Bomb (7-016C): Put Bomb into the Break Zone: Choose 1 Forward. Deal it 3000
-- damage, and deal 2000 damage to all the Forwards opponent controls.
-- Discard Bomb: Choose 1 Forward. Deal it 2000 damage. You can only use this
-- ability if Bomb is in your hand.
-- BLOCKED (not scripted): "Discard Bomb: ... You can only use this ability if
-- Bomb is in your hand." (needs activated abilities usable from the hand)
local FORWARD = { kind = "Forward" }
return {
    activated = {
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if not target then return end
            target:deal_damage(3000)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
                forward:deal_damage(2000)
            end
        end,
    },
}
