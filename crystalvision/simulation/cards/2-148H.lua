-- Zemus (Dark Backup): 《Dull》: Choose 1 Forward. It cannot be blocked this
-- turn.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:grant_keyword("Cannot Be Blocked") end
        end,
    },
}
