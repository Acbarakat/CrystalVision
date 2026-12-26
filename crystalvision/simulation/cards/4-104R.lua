-- Lancer (4-104R): 《ダル》, put Lancer into the Break Zone: Choose 1 Forward.
-- It gains First Strike until the end of the turn.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:grant_keyword("First Strike") end
        end,
    },
}
