-- Amon: When Amon enters the field, choose 1 Forward opponent controls. Dull
-- it. 《Dull》: Choose 1 Forward. Dull it.
local FORWARD = { kind = "Forward" }
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:dull() end
    end,
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:dull() end
        end,
    },
}
