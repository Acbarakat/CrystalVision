-- Esthar Soldier (4-100C): When Esthar Soldier enters the field, choose 1
-- Forward of cost 4 or less opponent controls. Dull it.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent", max_cost = 4 })
        if target then target:dull() end
    end,
}
