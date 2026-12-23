-- Ninja (3-090C): When Ninja enters the field, choose 1 dull Forward of cost
-- 2 or less opponent controls. Break it.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent", dull = true, max_cost = 2 })
        if target then target:destroy() end
    end,
}
