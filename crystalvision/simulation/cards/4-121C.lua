-- Adamantoise (4-121C): Put Adamantoise into the Break Zone: Choose 1 Forward.
-- During this turn, the next damage dealt to it is reduced by 3000 instead.
-- Draw 1 card.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if not target then return end
            target:reduce_next_damage(3000)
            ctx:draw(1)
        end,
    },
}
