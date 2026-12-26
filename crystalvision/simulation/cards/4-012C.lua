-- Goblin (4-012C): Put Goblin into the Break Zone: Choose 1 Forward you
-- control. It gains Haste until the end of the turn. Draw 1 card.
local MINE = { kind = "Forward", scope = "mine" }
return {
    activated = {
        discard_source = true,
        condition = function(ctx) return ctx:has_target(MINE) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(MINE)
            if not target then return end
            target:grant_keyword("Haste")
            ctx:draw(1)
        end,
    },
}
