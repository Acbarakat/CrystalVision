-- Yeoman (4-118C): Put Yeoman into the Break Zone: Choose 1 Forward. It gains
-- First Strike until the end of the turn. Draw 1 card.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if not target then return end
            target:grant_keyword("First Strike")
            ctx:draw(1)
        end,
    },
}
