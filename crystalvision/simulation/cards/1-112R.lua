-- Delita: entry breaks one of your Characters; Northswain's Strike breaks
-- the Forward blocking Delita and can only be used in the block response.
return { on_enter = function(ctx)
    local target = ctx:choose_character("mine")
    if target then target:destroy() end
end,
    activated = { cp_cost = { "Earth" }, special_discard = true,
        window = "block_response",
        condition = function(ctx)
            return ctx:source_is_attacker() and ctx:has_blocker()
        end,
        on_resolve = function(ctx)
            local target = ctx:blocking_forward()
            if target then target:destroy() end
        end } }
